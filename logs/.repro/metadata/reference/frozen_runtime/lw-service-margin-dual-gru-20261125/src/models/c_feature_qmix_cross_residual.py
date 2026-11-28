"""Optional Main-to-Route transfer between graph encoding and Route memory."""

import torch
from torch import Tensor, nn

from ..config import QMIX_CROSS_BACKBONE_MODES, QMIX_GATED_CROSS_BACKBONE
from .c_feature_qmix_agent import ARCHITECTURE_CONTRACT, CFeatureQNetwork


def cross_residual_architecture_contract(backbone_mode: str) -> dict:
    gated = backbone_mode == QMIX_GATED_CROSS_BACKBONE
    return {
        **ARCHITECTURE_CONTRACT,
        "name": "c_actor_features_main_to_route_residual_q_v1",
        "backbone_mode": backbone_mode,
        "cross_residual": {
            "direction": "main_gat_aggregate_to_route_gru_only",
            "donor_gradient": "stopped",
            "projection": "zero_initialized_bias_free_linear_then_tanh",
            "weight": "sigmoid_scalar_from_route_and_detached_main" if gated else "fixed_scalar",
            "initial_weight": 0.1,
            "maximum_weight": 0.2 if gated else 0.1,
            "optimizer_group": "route_scaled",
        },
    }


class MainToRouteResidual(nn.Module):
    """A bounded projected message with no gradient to the Main donor."""

    def __init__(self, width: int, *, gated: bool):
        super().__init__()
        # Adding an optional adapter must not change the caller's RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.projection = nn.Linear(width, width, bias=False)
            nn.init.zeros_(self.projection.weight)
            self.gate = nn.Linear(2 * width, 1) if gated else None
            if self.gate is not None:
                nn.init.zeros_(self.gate.weight)
                nn.init.zeros_(self.gate.bias)

    def forward(self, main_spatial: Tensor, route_spatial: Tensor) -> Tensor:
        source = main_spatial.detach()
        message = self.projection(source).tanh()
        weight = 0.1
        if self.gate is not None:
            joint = torch.cat((route_spatial, source), dim=-1)
            weight = 0.2 * self.gate(joint).sigmoid()
        return route_spatial + weight * message


class CrossResidualCFeatureQNetwork(CFeatureQNetwork):
    """Keep both D lanes and change only the input to the Route GRU."""

    def __init__(self, config):
        mode = config.training.qmix.c_feature_backbone_mode
        if mode not in QMIX_CROSS_BACKBONE_MODES:
            raise ValueError("Main-to-Route residual requires a cross-residual backbone mode")
        super().__init__(config)
        self.route_cross_residual = MainToRouteResidual(
            self.spec.encoder_hidden_dimension, gated=mode == QMIX_GATED_CROSS_BACKBONE,
        )

    @property
    def route_parameter_prefixes(self) -> tuple[str, ...]:
        return (*super().route_parameter_prefixes, "route_cross_residual.")

    def _features(self, batch, hidden):
        main_hidden, route_hidden = self._split_hidden(batch, hidden)
        main = self.backbone._backbone_features(batch, main_hidden)
        route_spatial = self.backbone._spatial_features(batch, private=True)
        route_input = self.route_cross_residual(main[2], route_spatial[0])
        recurrent, outgoing = self.backbone._recurrent_features(
            batch, route_input, route_hidden, private=True,
        )
        # The decoder still reads the original Route aggregate and endpoints.
        route = (recurrent, outgoing, *route_spatial)
        return main, route, torch.cat((main[1], outgoing), dim=-1)
