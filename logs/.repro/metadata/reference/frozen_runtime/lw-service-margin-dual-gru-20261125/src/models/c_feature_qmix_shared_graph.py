"""C-feature QMIX with one spatial encoder and separate Main and Route GRUs."""

import torch

from ..config import QMIX_SHARED_GRAPH_DUAL_GRU
from .c_feature_qmix_agent import ARCHITECTURE_CONTRACT, CFeatureQNetwork


SHARED_GRAPH_ARCHITECTURE_CONTRACT = {
    **ARCHITECTURE_CONTRACT,
    "name": "c_actor_features_shared_graph_dual_gru_v1",
    "backbone_mode": QMIX_SHARED_GRAPH_DUAL_GRU,
    "route_private_backbone": False,
    "route_private_gru": True,
    "spatial_encoder": "shared_self_public_and_graph_with_candidate_endpoints",
    "hidden": "separate_Main_and_Route_lanes",
    "optimizer": "shared_graph_and_Main_base_lr_Route_GRU_and_head_scaled_lr",
}


class SharedGraphDualGRUQNetwork(CFeatureQNetwork):
    backbone_mode = QMIX_SHARED_GRAPH_DUAL_GRU

    def __init__(self, config):
        if config.training.qmix.c_feature_backbone_mode != self.backbone_mode:
            raise ValueError("shared graph and dual GRUs require the matching C-feature QMIX mode")
        super().__init__(config)
        for name in ("self_encoder", "public_encoder", "graph_encoder"):
            delattr(self.backbone, "route_" + name)

    def _features(self, batch, hidden):
        main_hidden, route_hidden = self._split_hidden(batch, hidden)
        spatial = self.backbone._spatial_features(batch)
        main = self.backbone._recurrent_features(batch, spatial[0], main_hidden)
        route = self._route_recurrent_features(batch, spatial[0], route_hidden)
        return (*main, *spatial), (*route, *spatial), torch.cat((main[1], route[1]), dim=-1)

    def _route_recurrent_features(self, batch, spatial, hidden):
        return self.backbone._recurrent_features(batch, spatial, hidden, private=True)
