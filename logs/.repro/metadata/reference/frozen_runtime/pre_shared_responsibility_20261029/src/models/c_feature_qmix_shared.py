"""Single shared spatial/recurrent encoder for the D architecture ablation.

The inherited MAPPO settings describe D's matched scoring/credit interface.
The QMIX backbone-mode field owns this explicit architectural treatment.
Constructing the reference first preserves every surviving initialization draw;
only the four copied Route encoders are removed from the registered network.
"""
from dataclasses import replace

from .c_feature_qmix_agent import ARCHITECTURE_CONTRACT, CFeatureQNetwork


SHARED_ARCHITECTURE_CONTRACT = {
    **ARCHITECTURE_CONTRACT,
    "name": "c_actor_features_shared_single_q_v1",
    "route_private_backbone": False,
    "backbone_mode": "shared_single_v1",
    "hidden": "one_128_lane_shared_by_Route_and_Main",
    "route_context": "same_recurrent_spatial_and_candidate_tuple_as_Main",
    "initialization": "reference_D_draws_then_remove_copied_Route_encoders",
    "optimizer": "shared_encoder_base_lr_Route_scoring_head_scaled_lr",
}


class SharedCFeatureQNetwork(CFeatureQNetwork):
    """Keep all D scores/targets, sharing the complete encoder and its memory."""

    def __init__(self, config):
        if config.training.qmix.c_feature_backbone_mode != "shared_single_v1":
            raise ValueError("shared C-feature Q network requires shared_single_v1")
        super().__init__(config)
        for name in ("self_encoder", "public_encoder", "graph_encoder", "gru"):
            delattr(self.backbone, "route_" + name)
        self.backbone.route_private_backbone = False
        self.backbone.spec = replace(self.backbone.spec, route_private_backbone=False)
        self.spec = self.backbone.spec

    def _features(self, batch, hidden):
        batch.validate(self.spec)
        expected = (batch.self_features.shape[0], self.spec.uav_count,
                    self.spec.gru_hidden_dimension)
        if tuple(hidden.shape) != expected:
            raise ValueError("shared C-feature QMIX requires one shared hidden lane")
        shared = self.backbone._backbone_features(batch, hidden)
        return shared, shared, shared[1]
