"""Screen Event-Q 0.75 against 1.0 on identical archived replay, without updating models."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

from d_shared_gradients import forbidden, loss_components, parameter_group, sha256, vector_geometry


ROOT = Path(__file__).resolve().parents[2]
MODELS = {"D-Fixed": "d_fixed_seed42", "D-Shared": "d_shared_seed42"}
SHARED_RUNTIME = ROOT / "logs/.repro/metadata/reference/frozen_runtime/d_shared40k_20261024"
EPISODES = (3, 10, 17, 24, 31, 38, 45, 52, 59, 66, 73, 78)
CHUNKS = tuple((episode, (128, 384)[(index // 2) % 2]) for index, episode in enumerate(EPISODES))
SCALE = 0.75


def write_json(path, result):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def replay_subset(saved):
    chunks = [row for row in saved["sequences"] if row["episode"] in EPISODES]
    identities = {(row["episode"], row["first_slot"]) for row in chunks}
    if len(chunks) != len(identities) or identities != {(e, s) for e in EPISODES for s in range(0, 500, 32)}:
        raise ValueError("Missing complete replay episodes for the specified screen")
    records = {episode: saved["credit_records"][episode] for episode in EPISODES}
    if any([row["slot"] for row in episode] != list(range(500)) for episode in records.values()):
        raise ValueError("Archived task credit is incomplete")
    return {**saved, "sequences": chunks, "credit_records": records,
            "prefix_cache": [row for row in saved.get("prefix_cache", ()) if row["episode"] in EPISODES]}


def adam_layout(named, agent, cfg, payload):
    # Older Shared checkpoints did not store the optimizer parameter-name audit.
    prefixes = tuple("agent.backbone." + name for name in agent.backbone.route_parameter_prefixes)
    base = [name for name, _ in named if not name.startswith(prefixes)]
    route = [name for name, _ in named if name.startswith(prefixes)]
    reported = payload.get("optimizer_parameter_groups")
    name_groups = [group["parameter_names"] for group in reported] if reported is not None else [base, route]
    rates = (cfg.training.qmix.learning_rate,
             cfg.training.qmix.learning_rate * cfg.training.mappo.route_head_lr_scale)
    optimizer = payload["optimizer"]
    lookup = {}
    for settings, names, rate in zip(optimizer["param_groups"], name_groups, rates, strict=True):
        if settings["lr"] != rate or settings["weight_decay"] or settings["amsgrad"] or settings.get("maximize", False):
            raise ValueError("Unexpected historical Adam settings")
        for name, identifier in zip(names, settings["params"], strict=True):
            if name in lookup:
                raise ValueError("Duplicate parameter in historical optimizer grouping")
            lookup[name] = (settings, optimizer["state"].get(identifier))
    if set(lookup) != {name for name, _ in named}:
        raise ValueError("Optimizer grouping does not cover the actor and mixer")
    spans = []
    start = 0
    for name, parameter in named:
        end = start + parameter.numel()
        spans.append((start, end, *lookup[name]))
        start = end
    return spans


def adam_descent_direction(gradient, active, spans):
    import torch

    clipped = gradient * min(1., 10. / (float(gradient.norm()) + 1e-6))
    pieces = []
    for used, (first, last, settings, state) in zip(active, spans, strict=True):
        g = clipped[first:last]
        if not used:
            pieces.append(torch.zeros_like(g))
            continue
        beta1, beta2 = settings["betas"]
        average = (1 - beta1) * g
        square_average = (1 - beta2) * g.square()
        step = 1
        if state is not None:
            average = average + beta1 * state["exp_avg"].flatten()
            square_average = square_average + beta2 * state["exp_avg_sq"].flatten()
            step += int(state["step"])
        pieces.append(settings["lr"] * (average / (1 - beta1 ** step)) /
                      ((square_average / (1 - beta2 ** step)).sqrt() + settings["eps"]))
    return torch.cat(pieces)


def proxy_results(rows, spans):
    import torch

    results = []
    for train_fold in (0, 1):
        training = [row for i, row in enumerate(rows) if i % 2 == train_fold]
        total = torch.stack([row["total"] for row in training]).mean(0)
        event = torch.stack([row["event"] for row in training]).mean(0)
        active = tuple(any(values) for values in zip(*(row["active"] for row in training), strict=True))
        original = adam_descent_direction(total, active, spans)
        weighted = adam_descent_direction(total - (1 - SCALE) * event, active, spans)
        difference = (weighted - original).double()
        for i, row in enumerate(rows):
            if i % 2 == train_fold:
                continue
            # A positive dot product predicts a smaller held-out team TD loss.
            team = row["team"].double()
            default = float(torch.dot(team, original.double()))
            delta = float(torch.dot(team, difference))
            results.append({"held_episode": row["episode"], "held_first_slot": row["slot"],
                            "training_fold": train_fold, "team_td_loss": row["team_loss"],
                            "predicted_reduction_weight_1": default,
                            "predicted_reduction_weight_075": default + delta,
                            "predicted_improvement_075_minus_1": delta})
    return sorted(results, key=lambda row: row["held_episode"])


def summarize(proxies):
    delta = [row["predicted_improvement_075_minus_1"] for row in proxies]
    denominator = sum(abs(row["predicted_reduction_weight_1"]) for row in proxies)
    return {"held_chunks": len(delta), "stronger_descent": sum(value > 0 for value in delta),
            "weaker_descent": sum(value < 0 for value in delta), "ties": sum(value == 0 for value in delta),
            "mean_delta": mean(delta),
            "relative_delta_pct_of_baseline_absolute_descent": 100 * sum(delta) / denominator if denominator else None}


def worker(model, runtime, checkpoints, output):
    sys.path.insert(0, str(runtime))
    import torch
    from src.env.environment import U2UMECEnvironment
    from src.models.c_feature_qmix_credit import credit_return_targets
    from src.models.factorized_gat_qmix import FactorizedQMIX
    from src.models.qmix_continuation import source_config, state_digest
    from src.models.qmix_recurrent import reconstruct_replay_sequences
    from src.models.qmix_replay import QMIXLearner, SequenceReplay
    from src.models.qmix_trainer import implementation_fingerprints, validate_checkpoint_contract

    torch.set_num_threads(1)
    donor_payloads = {name: torch.load(path, weights_only=True, mmap=True, map_location="cpu")
                      for name, path in checkpoints.items()}
    payload = donor_payloads[model]
    if payload["implementation_source_sha256"] != implementation_fingerprints():
        raise ValueError(f"Checkpoint implementation fingerprint differs for {model}")
    validate_checkpoint_contract(payload)
    config = source_config(payload)
    if (config.seed, payload["steps"], payload["kind"], payload["method_id"]) != (42, 40000, "final", "c_feature_credit_qmix"):
        raise ValueError("Expected a seed42 budget-end C-feature QMIX model")
    online = FactorizedQMIX(config).cpu().eval()
    target = FactorizedQMIX(config).cpu().eval().requires_grad_(False)
    online.load_state_dict(payload["online"], strict=True)
    target.load_state_dict(payload["target"], strict=True)
    actor_signature = state_digest({"online": online.state_dict(), "target": target.state_dict()})
    optimizer_signature = state_digest(payload["optimizer"])
    named = [(name, p) for name, p in online.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    spans = adam_layout(named, online.agent, config, payload)
    encoder_group = "route_encoder" if model == "D-Fixed" else "main_encoder"
    encoder_mask = torch.cat([torch.full((p.numel(),), parameter_group(name) == encoder_group, dtype=torch.bool)
                              for name, p in named])

    def flatten(gradients):
        return torch.cat([(torch.zeros_like(p) if g is None else g.detach()).flatten()
                          for g, p in zip(gradients, params, strict=True)])

    results = []
    with ExitStack() as stack:
        for cls, method in ((torch.optim.Adam, "__init__"), (torch.optim.Adam, "step"),
                            (U2UMECEnvironment, "reset"), (U2UMECEnvironment, "step"), (QMIXLearner, "update")):
            stack.enter_context(patch.object(cls, method, forbidden))
        for donor, saved in donor_payloads.items():
            replay = SequenceReplay.from_state(replay_subset(saved["replay"]))
            replay_signature = state_digest(replay.to_state())
            chunks = {(row.episode, row.first_slot): row for row in replay.sequences}
            rows, geometry = [], []
            for episode, slot in CHUNKS:
                (sequence,), _ = reconstruct_replay_sequences(online, target, (chunks[episode, slot],), replay)
                targets, _ = credit_return_targets(online, target, (sequence,), replay, "cpu", config.training.qmix.gamma)
                actions = online.agent.actions(sequence.actor, sequence.hidden, sequence.contracts,
                                               proposals=sequence.proposals)
                if not torch.equal(actions.active, sequence.active):
                    raise ValueError("An archived legal support changed during replay")
                losses, stats, _, total = loss_components(online, target, sequence, actions, replay,
                                                           config.training.qmix.gamma, *targets[0])
                team = flatten(torch.autograd.grad(losses["team"], params, allow_unused=True, retain_graph=True))
                event = flatten(torch.autograd.grad(losses["route_event"], params, allow_unused=True, retain_graph=True))
                base = flatten(torch.autograd.grad(losses["team"] + losses["responsibility"], params,
                                                    allow_unused=True, retain_graph=True))
                native = torch.autograd.grad(total, params, allow_unused=True)
                rows.append({"episode": episode, "slot": slot, "team": team, "event": event, "total": flatten(native),
                             "active": tuple(g is not None for g in native), "team_loss": float(losses["team"].detach())})
                geometry.append({"episode": episode, "first_slot": slot, "event_labels": stats["route_credit_samples"],
                                 **vector_geometry(event[encoder_mask], base[encoder_mask])})
                print(f"{model} on {donor}: {len(rows)}/{len(CHUNKS)} replay chunks", flush=True)
            if replay_signature != state_digest(replay.to_state()):
                raise ValueError(f"Archived replay changed in memory: {donor}")
            proxies = proxy_results(rows, spans)
            results.append({"model": model, "replay_source": donor, "summary": summarize(proxies),
                            "crossfit": proxies, "encoder_group": encoder_group, "event_vs_base_gradients": geometry})
    if actor_signature != state_digest({"online": online.state_dict(), "target": target.state_dict()}):
        raise ValueError("The replay screen mutated model weights")
    if optimizer_signature != state_digest(payload["optimizer"]):
        raise ValueError("The replay screen mutated archived optimizer state")
    write_json(output / f"{model}.json", {"status": "PASS", "model": model, "results": results})
    return results


def main():
    index = json.loads((ROOT / "logs/experiment_batches.json").read_text(encoding="utf-8"))["runs"]
    evidence = {name: index[key] for name, key in MODELS.items()}
    checkpoints = {name: ROOT / record["checkpoint"] for name, record in evidence.items()}
    hashes = {name: sha256(path) for name, path in checkpoints.items()}
    if any(hashes[name] != evidence[name]["checkpoint_sha256"] for name in MODELS):
        raise ValueError("Archived model identity changed before replay screening")
    output = ROOT / "logs/diagnostics/route-event-weight-replay-screen-20261123"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", {
        "training_seed": 42, "checkpoint_steps": 40000, "checkpoint_sha256": hashes,
        "script_sha256": sha256(Path(__file__)), "replay_chunks_per_donor": CHUNKS, "weights": [1., SCALE],
        "fold_rule": "alternate archived episodes between two disjoint gradient/held-out folds, then swap",
        "metric": "first-order held-out team TD reduction under analytic clipped Adam descent; weights are never updated",
        "new_environment_steps": 0, "optimizer_updates": 0,
    })
    print("PASS checkpoint preflight. Starting cross-fitted archived replay screen.", flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        fixed = pool.submit(worker, "D-Fixed", ROOT, checkpoints, output)
        shared = pool.submit(worker, "D-Shared", SHARED_RUNTIME, checkpoints, output)
        results = fixed.result() + shared.result()
    if any(sha256(path) != hashes[name] for name, path in checkpoints.items()):
        raise ValueError("An archived checkpoint changed during replay screening")
    write_json(output / "validation.json", {
        "status": "PASS", "new_environment_steps": 0, "optimizer_updates": 0,
        "new_training_runs": 0, "checkpoint_sha256": hashes,
        "total_model_chunks": sum(row["summary"]["held_chunks"] for row in results),
        "worker_receipt_sha256": {name: sha256(output / f"{name}.json") for name in MODELS},
        "summaries": [{key: row[key] for key in ("model", "replay_source", "summary")} for row in results],
    })
    for row in results:
        print(row["model"], row["replay_source"], row["summary"])
    print(f"PASS: {output / 'validation.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
