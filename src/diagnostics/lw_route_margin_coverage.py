"""Count actor-visible service-margin signs on the registered LW replay inputs."""
from collections import Counter
import json
from pathlib import Path

import torch

from src.models.route_physical_relations import RoutePhysicalRelationExtractor
from .lw_memory_probe import PROTOCOL, ROOT, digest
from .lw_memory_probe_inputs import load_inputs


@torch.inference_mode()
def count_episode(chunks, extractor):
    counts = Counter()
    for chunk in chunks:
        actor = chunk.actor
        relations = extractor.extract(actor.self_features, actor.neighbor_public_features,
                                      actor.edge_features)
        legal = actor.action_masks["route"]
        eligible = legal.sum(-1) >= 2
        # The official domain is idle, local, defer, then non-self nodes.
        destinations = torch.cat((legal[..., 1:2], legal[..., 3:]), dim=-1)
        valid = destinations & relations.raw["service_valid"] & eligible.unsqueeze(-1)
        margin = relations.raw["slack_margin_s"]
        negative = (valid & (margin < 0)).any(-1)
        nonnegative = (valid & (margin >= 0)).any(-1)
        signs_differ = negative & nonnegative
        more_than_three = relations.raw["slack_s"][..., 0] > 3.5 * extractor.slot_s
        counts.update({
            "eligible_route_decisions": int(eligible.sum()),
            "legal_remote_available": int((eligible & destinations[..., 1:].any(-1)).sum()),
            "valid_local_and_some_valid_remote": int((valid[..., 0] & valid[..., 1:].any(-1)).sum()),
            "at_least_two_valid_destinations": int((valid.sum(-1) >= 2).sum()),
            "mixed_margin_signs": int(signs_differ.sum()),
            "mixed_with_more_than_three_slots": int((signs_differ & more_than_three).sum()),
            "only_observed_nonnegative": int((nonnegative & ~negative).sum()),
            "only_observed_negative": int((negative & ~nonnegative).sum()),
            "no_valid_estimate": int((eligible & ~valid.any(-1)).sum()),
        })
    if counts["eligible_route_decisions"] != sum(counts[k] for k in (
            "mixed_margin_signs", "only_observed_nonnegative", "only_observed_negative",
            "no_valid_estimate")):
        raise ValueError("Margin categories did not partition the eligible Route decisions")
    return counts


def main():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    path = ROOT / "logs/lw_route_margin_coverage_20261124.json"
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    result = {"scope": "Exploratory input coverage only, no policy predictions",
              "source_sha256": digest(Path(__file__)), "probe_protocol_sha256": digest(PROTOCOL),
              "episode_ids": protocol["episode_ids"], "sources": {}}
    for source in protocol["replay_sources"]:
        print(f"Reading archived inputs from {source}", flush=True)
        agent, config, pool, identity = load_inputs(source, protocol["episode_ids"])
        if tuple(config.action.route_fixed_actions) != ("idle", "local", "defer"):
            raise ValueError("Unexpected Route action domain")
        extractor = RoutePhysicalRelationExtractor(config, agent.spec)
        rows = {e: count_episode(chunks, extractor) for e, chunks in pool.items()}
        summary = sum(rows.values(), Counter())
        result["sources"][source] = {"checkpoint_sha256": identity["checkpoint_sha256"],
                                     "episodes": rows, "counts": summary}
        print(source, dict(summary), flush=True)
        del pool, agent
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
