"""Fixed Main-to-Route and Route-to-Main residuals for C-feature QMIX."""

import torch

from .c_feature_qmix_cross_residual import (
    CrossResidualCFeatureQNetwork,
    MainToRouteResidual,
    cross_residual_architecture_contract,
)


BIDIRECTIONAL_MODE = "dual_bidirectional_fixed_v1"


def bidirectional_architecture_contract():
    contract = cross_residual_architecture_contract(BIDIRECTIONAL_MODE)
    contract["name"] = "c_actor_features_bidirectional_residual_q_v1"
    main_to_route = contract.pop("cross_residual")
    contract["cross_residual"] = {
        "main_to_route": main_to_route,
        "route_to_main": {
            **main_to_route,
            "direction": "route_gat_aggregate_to_main_gru_only",
            "optimizer_group": "base",
        },
        "donor_features": "unfused_spatial_aggregates",
    }
    return contract


class BidirectionalResidualCFeatureQNetwork(CrossResidualCFeatureQNetwork):
    """Use each original spatial aggregate once and keep two GRU state lanes."""

    def __init__(self, config):
        if config.training.qmix.c_feature_backbone_mode != BIDIRECTIONAL_MODE:
            raise ValueError("Bidirectional residual requires its explicit backbone mode")
        super().__init__(config)
        self.main_cross_residual = MainToRouteResidual(self.spec.encoder_hidden_dimension, gated=False)

    def _features(self, batch, hidden):
        main_hidden, route_hidden = self._split_hidden(batch, hidden)
        main_spatial = self.backbone._spatial_features(batch)
        route_spatial = self.backbone._spatial_features(batch, private=True)
        main_input = self.main_cross_residual(route_spatial[0], main_spatial[0])
        route_input = self.route_cross_residual(main_spatial[0], route_spatial[0])
        main, main_out = self.backbone._recurrent_features(batch, main_input, main_hidden)
        route, route_out = self.backbone._recurrent_features(batch, route_input, route_hidden, private=True)
        # Scoring still uses each unmodified aggregate and its endpoint context.
        return (main, main_out, *main_spatial), (route, route_out, *route_spatial), torch.cat(
            (main_out, route_out), dim=-1,
        )
