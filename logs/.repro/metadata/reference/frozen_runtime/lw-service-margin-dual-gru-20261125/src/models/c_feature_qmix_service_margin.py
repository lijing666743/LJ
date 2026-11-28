"""Inject actor-visible destination service margins into the Route GRU update gate."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import QMIX_SERVICE_MARGIN_DUAL_GRU
from .c_feature_qmix_shared_graph import SHARED_GRAPH_ARCHITECTURE_CONTRACT, SharedGraphDualGRUQNetwork
from .route_physical_relations import FEATURE_FIELDS


MARGIN_FIELDS = ("minimum_log_margin", "maximum_log_margin", "feasible_fraction", "valid_fraction")
MARGIN_INDEX = FEATURE_FIELDS.index("slack_margin_s")
SERVICE_MARGIN_ARCHITECTURE_CONTRACT = {
    **SHARED_GRAPH_ARCHITECTURE_CONTRACT,
    "name": "c_actor_features_service_margin_dual_gru_v1",
    "backbone_mode": QMIX_SERVICE_MARGIN_DUAL_GRU,
    "route_update_gate": {
        "input": "actor_visible_legal_local_and_remote_service_estimates",
        "aggregation": MARGIN_FIELDS,
        "missing": "zero_vector_no_gate_effect",
        "injection": "zero_initialized_bias_free_scalar_added_to_update_preactivation",
    },
}


@dataclass(frozen=True)
class RouteMarginInputs:
    features: Tensor
    legal: Tensor
    valid: Tensor
    margin_seconds: Tensor
    node_ids: Tensor


def route_margin_inputs(batch, extractor) -> RouteMarginInputs:
    relation = extractor.extract(batch.self_features, batch.neighbor_public_features, batch.edge_features)
    route_mask = batch.action_masks["route"]
    # The fixed action indices for Idle and Defer carry no destination.
    legal = torch.cat((route_mask[..., 1:2], route_mask[..., 3:]), dim=-1)
    if legal.shape != relation.raw["service_valid"].shape:
        raise ValueError("Route action support is not aligned with service estimates")
    valid = legal & relation.raw["service_valid"]
    margin = relation.raw["slack_margin_s"]
    scaled = relation.features[..., MARGIN_INDEX]
    count = valid.sum(dim=-1)
    has_service = count > 0
    zeros = torch.zeros_like(scaled[..., 0])
    minimum = torch.where(has_service, scaled.masked_fill(~valid, torch.inf).amin(-1), zeros)
    maximum = torch.where(has_service, scaled.masked_fill(~valid, -torch.inf).amax(-1), zeros)
    feasible = (valid & (margin >= 0)).sum(-1) / count.clamp_min(1)
    observable = count / legal.sum(-1).clamp_min(1)
    features = torch.stack((minimum, maximum, feasible, observable), dim=-1)
    return RouteMarginInputs(features, legal, valid, margin, relation.node_ids)


def route_gru_step(gru, x: Tensor, h: Tensor, shift: Tensor) -> tuple[Tensor, Tensor]:
    ar, az, an = F.linear(x, gru.weight_ih_l0, gru.bias_ih_l0).chunk(3, dim=-1)
    br, bz, bn = F.linear(h, gru.weight_hh_l0, gru.bias_hh_l0).chunk(3, dim=-1)
    reset = (ar + br).sigmoid()
    update = (az + bz + shift).sigmoid()
    proposal = (an + reset * bn).tanh()
    return (h - proposal) * update + proposal, update


class ServiceMarginDualGRUQNetwork(SharedGraphDualGRUQNetwork):
    backbone_mode = QMIX_SERVICE_MARGIN_DUAL_GRU

    def __init__(self, config):
        super().__init__(config)
        self.route_margin_weight = nn.Parameter(torch.zeros(len(MARGIN_FIELDS)))
        self.route_memory_observer = None

    @property
    def route_parameter_prefixes(self) -> tuple[str, ...]:
        return (*super().route_parameter_prefixes, "route_margin_weight")

    def _route_recurrent_features(self, batch, spatial, hidden):
        margin = route_margin_inputs(batch, self.backbone.route_decoder.physical_extractor)
        shift = F.linear(margin.features, self.route_margin_weight.unsqueeze(0))
        outputs = []
        for step in range(spatial.shape[1]):
            previous = hidden * (~batch.episode_starts[:, step]).unsqueeze(-1).to(hidden)
            hidden, update = route_gru_step(self.backbone.route_gru, spatial[:, step], previous, shift[:, step])
            outputs.append(hidden)
            if self.route_memory_observer is not None:
                self.route_memory_observer(step, margin, shift[:, step], update, previous, hidden)
        return torch.stack(outputs, dim=1), hidden
