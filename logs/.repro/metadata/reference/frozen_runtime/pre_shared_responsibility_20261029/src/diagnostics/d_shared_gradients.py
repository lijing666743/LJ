"""Fixed real-replay loss-gradient probes; no environment or optimizer calls.

Run as a standalone script so each worker imports exactly one verified frozen
``src`` package. The model's own strict continuation loader remains in force.
Diagnostic replay subsets are derived artifacts, never training checkpoints.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
RUNS = {
    "D": {
        "snapshot": "cd40k_20261023",
        "manifest": "fb88406a143f4ffda8ea751b7ea4c470b7adf0bb5ff2107a0cce14cba715463a",
        "schema": "frozen_cd_runtime.v1",
        "checkpoint": "logs/strong_baselines/development/c_feature_credit_qmix/seed42/40k/c_feature_credit_qmix__remote_stress_v2__seed-42__cfg-c3a332b8ec5f__git-eb1140cefc4a/checkpoints/final.pt",
        "mode": "dual_private_v1",
    },
    "Shared": {
        "snapshot": "d_shared40k_20261024",
        "manifest": "09c8cb589ef74730e7bb5e53f1e28636df2f36986d4a3e7fe7466a6b986491a8",
        "schema": "frozen_cd_shared_runtime.v1",
        "checkpoint": "logs/ablations/d_shared_backbone/seed42/40k/c_feature_credit_qmix__remote_stress_v2__seed-42__cfg-0802d2bc56e6__git-eb1140cefc4a/checkpoints/final.pt",
        "mode": "shared_single_v1",
    },
}
EPISODES = (0, 26, 53, 79)
OFFSETS = (128, 384)
LOG = ROOT / "logs/diagnostics/d_shared_20261024"
AUDIT = ROOT / "metadata/audits/ablations/20261024_d_shared_diagnostics"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_new(path, data):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT) or any(x.lower() in {".agents", "knowledge", ".git"} for x in path.relative_to(ROOT).parts):
        raise ValueError("diagnostic output escapes its allowed workspace")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def verify_snapshot(variant):
    run = RUNS[variant]
    frozen = ROOT / "metadata/reference/frozen_runtime" / run["snapshot"]
    manifest = frozen / "manifest.json"
    if sha256(manifest) != run["manifest"]:
        raise ValueError("frozen manifest identity differs")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema") != run["schema"]:
        raise ValueError("frozen manifest schema differs")
    for relative, digest in data["files"].items():
        path = (frozen / relative).resolve()
        if not path.is_relative_to(frozen.resolve()) or sha256(path) != digest:
            raise ValueError("frozen file identity differs: " + relative)
    for relative, digest in data["qmix_fingerprints"].items():
        if data["files"].get(relative) != digest:
            raise ValueError("frozen scientific fingerprint is inconsistent")
    return frozen


def activate(variant):
    if any(name == "src" or name.startswith("src.") for name in sys.modules):
        raise RuntimeError("worker must start in a fresh standalone process")
    frozen = verify_snapshot(variant)
    sys.path.insert(0, str(frozen))
    import torch
    torch.set_num_threads(1)
    from src.models.qmix_continuation import load_continuation_checkpoint, source_config
    checkpoint = ROOT / RUNS[variant]["checkpoint"]
    before = sha256(checkpoint)
    payload = load_continuation_checkpoint(checkpoint)
    config = source_config(payload)
    mode = getattr(config.training.qmix, "c_feature_backbone_mode", "dual_private_v1")
    if (config.method_id != "c_feature_credit_qmix" or config.seed != 42 or
            payload["steps"] != 40000 or payload["next_episode"] != 80 or
            payload["update_count"] != 1249 or payload["kind"] != "final" or mode != RUNS[variant]["mode"]):
        raise ValueError("diagnostic source is not the fixed seed42 40k variant")
    return payload, config, checkpoint, before


def select_replay_state(replay):
    """Keep complete predetermined episodes, including their real future labels."""
    chunks = [seq for seq in replay["sequences"] if seq["episode"] in EPISODES]
    identities = [(seq["episode"], seq["first_slot"]) for seq in chunks]
    expected = {(episode, offset) for episode in EPISODES for offset in range(0, 500, 32)}
    if len(identities) != len(set(identities)) or set(identities) != expected:
        raise ValueError("selected episodes lack complete contiguous real chunks")
    credit = {episode: replay["credit_records"][episode] for episode in EPISODES}
    if any(len(records) != 500 or [row["slot"] for row in records] != list(range(500)) for records in credit.values()):
        raise ValueError("selected credit history is incomplete")
    return {**replay, "sequences": chunks, "credit_records": credit,
            "prefix_cache": [item for item in replay.get("prefix_cache", ()) if item["episode"] in EPISODES]}


def scientific_signature(config):
    resolved = config.resolved_dict()
    selected = {k: resolved[k] for k in ("environment", "action", "reproducibility", "reward", "training")}
    # resolved_dict returns a new structure; do not edit the original config.
    selected["training"]["qmix"].pop("c_feature_backbone_mode", None)
    return hashlib.sha256(json.dumps(selected, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def validate_replay_receipt(saved, receipt, source, expected_science):
    identity = ("source_variant", "source_checkpoint_sha256", "source_config_hash", "selected_replay_sha256")
    if (saved.get("not_a_model_checkpoint") is not True or
            any(saved.get(key) != receipt.get(key) for key in identity) or
            saved["source_variant"] != source or saved["episodes"] != EPISODES or saved["offsets"] != OFFSETS or
            saved["scientific_signature_except_backbone_mode"] != expected_science):
        raise ValueError("cross-model replay science/selection/source contract differs")


def export_replay(variant):
    import torch
    payload, config, checkpoint, before = activate(variant)
    selected = select_replay_state(payload["replay"])
    from src.models.qmix_continuation import state_digest
    output = LOG / ("fixed_replay_" + variant + ".pt")
    output.parent.mkdir(parents=True, exist_ok=True)
    data = {"schema": "readonly_replay_subset.v1", "not_a_model_checkpoint": True,
            "source_variant": variant, "source_checkpoint_sha256": before,
            "source_config_hash": config.config_hash, "scientific_signature_except_backbone_mode": scientific_signature(config),
            "episodes": EPISODES, "offsets": OFFSETS,
            "replay": selected, "selected_replay_sha256": state_digest(selected)}
    with output.open("xb") as stream:
        torch.save(data, stream)
    if sha256(checkpoint) != before:
        raise ValueError("source checkpoint changed during replay extraction")
    write_new(AUDIT / ("replay_" + variant + ".json"), {
        k: v for k, v in data.items() if k != "replay"
    } | {"subset_file": str(output.relative_to(ROOT)), "subset_file_sha256": sha256(output),
         "complete_real_episode_count": 4, "selected_real_chunks": 64,
         "new_environment_steps": 0, "optimizer_updates": 0})


def vector_geometry(a, b):
    """Cosine is undefined for a zero vector; do not manufacture alignment."""
    import torch
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("gradient vectors must be matching and finite")
    na, nb = float(a.double().norm()), float(b.double().norm())
    dot = float(torch.dot(a.double(), b.double()))
    return {"first_norm": na, "second_norm": nb, "dot": dot,
            "cosine": None if na == 0 or nb == 0 else max(-1., min(1., dot / (na * nb)))}


def parameter_group(name):
    prefix = "agent.backbone."
    if name.startswith(tuple(prefix + item + "." for item in ("self_encoder", "public_encoder", "graph_encoder", "gru"))):
        return "main_encoder"
    if name.startswith(tuple(prefix + "route_" + item + "." for item in ("self_encoder", "public_encoder", "graph_encoder", "gru"))):
        return "route_encoder"
    if name.startswith(prefix + "action_heads.route."):
        return "route_head"
    if name.startswith("mixer."):
        return "mixer"
    if name.startswith("route_task_value."):
        return "task_value"
    return "other_agent"


def loss_components(online, target, sequence, output, replay, gamma, team_target, role_target):
    """Independent decomposition checked against the frozen learner's exact loss."""
    import torch
    from src.models.c_feature_qmix_credit import task_credit_labels, auxiliary_losses
    zero = output.utilities.sum() * 0.
    result = {"team": .5 * (online.mixer(output.utilities, sequence.state) - team_target).square().mean(),
              "responsibility": .5 * (output.utilities - role_target).square().mean(),
              "route_event": zero, "task_value": zero, "tx_pair": zero}
    routes, values = task_credit_labels(target, sequence, replay, gamma, "cpu")
    if routes:
        ti = torch.tensor([r[0] for r in routes]); ai = torch.tensor([r[1] for r in routes])
        qi = output.indices["route"][0, ti, ai]
        prediction = output.credit_values["route"][0, ti, ai, qi]
        result["route_event"] = .5 * (prediction - prediction.new_tensor([r[2] for r in routes])).square().mean()
    if values:
        ti = torch.tensor([r[0] for r in values])
        states = sequence.state[0, ti]
        prediction = online.route_task_value(states, states.new_tensor([r[1] for r in values]))
        result["task_value"] = .5 * (prediction - prediction.new_tensor([r[2] for r in values])).square().mean()
    pairs = [(t, p) for t, row in enumerate(replay.credit_records[sequence.episode][sequence.first_slot:sequence.first_slot + sequence.length]) for p in row["tx_pairs"]]
    if pairs:
        ti = torch.tensor([r[0] for r in pairs]); ai = torch.tensor([r[1]["source"] for r in pairs])
        binary = output.credit_values["tx_upper"][0, ti, ai]
        label = binary.new_tensor([p["G_T"] - p["G_I"] for _, p in pairs])
        result["tx_pair"] = .5 * ((binary[:, 1] - binary[:, 0]) - label).square().mean()
    official, stats = auxiliary_losses(online, target, sequence, output, replay, gamma, role_target, "cpu")
    reconstructed = result["responsibility"] + result["route_event"] + .5 * result["task_value"] + .5 * result["tx_pair"]
    if not torch.allclose(official, reconstructed, atol=1e-7, rtol=1e-6):
        raise ValueError("decomposed loss differs from the frozen learner")
    result["task_value"] = result["task_value"] * .5
    result["tx_pair"] = result["tx_pair"] * .5
    return result, stats, [float(r[2]) for r in routes], result["team"] + official


def component_gradient_vectors(components, named, official_total):
    import torch
    vectors = {}
    for key, loss in components.items():
        gradients = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True, retain_graph=True)
        vectors[key] = torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1) for (_, p), g in zip(named, gradients)])
    total = sum(vectors.values())
    actual = torch.autograd.grad(official_total, [p for _, p in named], allow_unused=True)
    actual = torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1) for (_, p), g in zip(named, actual)])
    if not torch.allclose(total, actual, atol=2e-5, rtol=2e-4):
        raise ValueError("sum of component gradients differs from frozen full-loss backward")
    return vectors, total


def gradient_probe(online, target, sequence, replay, config):
    import torch
    from src.models.qmix_recurrent import reconstruct_replay_sequences
    from src.models.c_feature_qmix_credit import credit_return_targets
    (sequence,), context = reconstruct_replay_sequences(online, target, (sequence,), replay)
    targets, _ = credit_return_targets(online, target, (sequence,), replay, "cpu", config.training.qmix.gamma)
    output = online.agent.actions(sequence.actor, sequence.hidden, sequence.contracts, proposals=sequence.proposals)
    if not torch.equal(output.active, sequence.active):
        raise ValueError("cross-model saved actions changed active support")
    components, stats, labels, official_total = loss_components(online, target, sequence, output, replay,
        config.training.qmix.gamma, *targets[0])
    named = [(name, p) for name, p in online.named_parameters() if p.requires_grad]
    vectors, total = component_gradient_vectors(components, named, official_total)
    groups = {}
    start = 0
    for name, p in named:
        groups.setdefault(parameter_group(name), []).append((start, start + p.numel()))
        start += p.numel()
    grouped = {}
    for group, spans in groups.items():
        chunk = {key: torch.cat([value[a:b] for a, b in spans]) for key, value in vectors.items()}
        base = chunk["team"] + chunk["responsibility"]
        grouped[group] = {"parameter_count": sum(b-a for a, b in spans),
            "weighted_loss_gradient_norms": {key: float(value.double().norm()) for key, value in chunk.items()},
            "route_vs_team": vector_geometry(chunk["route_event"], chunk["team"]),
            "route_vs_responsibility": vector_geometry(chunk["route_event"], chunk["responsibility"]),
            "route_vs_base": vector_geometry(chunk["route_event"], base)}
    norm = float(total.double().norm())
    without_event = total - vectors["route_event"]
    without_package = without_event - vectors["task_value"]
    return {"episode": sequence.episode, "first_slot": sequence.first_slot, "real_chunk_length": sequence.length,
        "rebuilt_hidden_dimension": sequence.hidden.shape[-1], "prefix_context_slots": context,
        "weighted_losses": {key: float(value.detach()) for key, value in components.items()},
        "sample_counts": {key: value for key, value in stats.items() if key.endswith("samples")},
        "route_event_labels": {"count": len(labels), "mean": sum(labels) / len(labels) if labels else None,
                               "min": min(labels) if labels else None, "max": max(labels) if labels else None},
        "groups": grouped, "all_parameter_gradient_norm": norm,
        "clip_scale_if_single_chunk_update": min(1., 10. / (norm + 1e-6)),
        "norm_without_route_event": float(without_event.double().norm()),
        "norm_without_route_package": float(without_package.double().norm()),
        "gradient_sum_matches_full_backward": True,
        "clip_boundary": "single diagnostic chunk; actual training averages 32 replay chunks before clipping"}


def forbidden(*args, **kwargs):
    raise AssertionError("diagnostic attempted environment interaction or optimizer creation/update")


def probe_variant(variant):
    payload, config, checkpoint, before = activate(variant)
    import torch
    from src.models.factorized_gat_qmix import FactorizedQMIX
    from src.models.qmix_continuation import state_digest
    from src.models.qmix_replay import SequenceReplay
    from src.env.environment import U2UMECEnvironment
    online = FactorizedQMIX(config).cpu().eval()
    target = FactorizedQMIX(config).cpu().eval().requires_grad_(False)
    online.load_state_dict(payload["online"], strict=True)
    target.load_state_dict(payload["target"], strict=True)
    model_before = state_digest({"online": online.state_dict(), "target": target.state_dict()})
    optimizer_before = state_digest(payload["optimizer"])
    rng_before = torch.get_rng_state().clone()
    rows = []
    with ExitStack() as stack:
        for cls, method in ((torch.optim.Adam, "__init__"), (torch.optim.Optimizer, "step"),
                            (U2UMECEnvironment, "reset"), (U2UMECEnvironment, "step")):
            stack.enter_context(patch.object(cls, method, forbidden))
        for source in RUNS:
            path = LOG / ("fixed_replay_" + source + ".pt")
            receipt = json.loads((AUDIT / ("replay_" + source + ".json")).read_text(encoding="utf-8"))
            if sha256(path) != receipt["subset_file_sha256"]:
                raise ValueError("fixed replay file identity differs")
            saved = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
            if saved["schema"] != "readonly_replay_subset.v1" or state_digest(saved["replay"]) != saved["selected_replay_sha256"]:
                raise ValueError("fixed replay content differs")
            validate_replay_receipt(saved, receipt, source, scientific_signature(config))
            replay = SequenceReplay.from_state(saved["replay"])
            replay_before = state_digest(replay.to_state())
            selected = {(s.episode, s.first_slot): s for s in replay.sequences}
            for episode in EPISODES:
                for offset in OFFSETS:
                    probe = gradient_probe(online, target, selected[episode, offset], replay, config)
                    rows.append({"model_variant": variant, "replay_source": source, **probe})
                    print(json.dumps({"model": variant, "replay": source, "episode": episode,
                        "offset": offset, "completed_probes": len(rows), "optimizer_updates": 0}), flush=True)
            if state_digest(replay.to_state()) != replay_before:
                raise ValueError("read-only probe changed replay or its random stream")
    if (state_digest({"online": online.state_dict(), "target": target.state_dict()}) != model_before or
            state_digest(payload["optimizer"]) != optimizer_before or not torch.equal(rng_before, torch.get_rng_state())):
        raise ValueError("read-only probe changed weights, optimizer, or torch RNG")
    if sha256(checkpoint) != before:
        raise ValueError("diagnostic changed source checkpoint")
    frozen = ROOT / "metadata/reference/frozen_runtime" / RUNS[variant]["snapshot"]
    loaded = {name: Path(module.__file__).resolve() for name, module in sys.modules.items()
              if (name == "src" or name.startswith("src.")) and getattr(module, "__file__", None)}
    if not loaded or any(not path.is_relative_to(frozen.resolve()) for path in loaded.values()):
        raise ValueError("worker mixed source runtimes")
    prefixes = tuple("agent.backbone." + p for p in online.agent.backbone.route_parameter_prefixes)
    learning_rates = {}
    for name, p in online.named_parameters():
        group = parameter_group(name)
        lr = config.training.qmix.learning_rate * (config.training.mappo.route_head_lr_scale if name.startswith(prefixes) else 1.)
        entry = learning_rates.setdefault(group, {"parameter_count": 0, "learning_rates": []})
        entry["parameter_count"] += p.numel()
        if lr not in entry["learning_rates"]:
            entry["learning_rates"].append(lr)
    write_new(AUDIT / ("gradient_" + variant + ".json"), {
        "schema": "d_shared_fixed_replay_gradients.v1", "status": "PASS", "model_variant": variant,
        "checkpoint": RUNS[variant]["checkpoint"], "checkpoint_sha256": before,
        "snapshot_manifest_sha256": RUNS[variant]["manifest"], "config_hash": config.config_hash,
        "strict_loader": "frozen load_continuation_checkpoint including ancestor hashes and source/contract checks",
        "all_imported_src_modules_under_own_frozen_root": True,
        "diagnostic_script_sha256": sha256(Path(__file__)),
        "probe_count": len(rows), "probes": rows, "learning_rate_groups": learning_rates,
        "optimizer_created": False, "optimizer_updates": 0, "environment_steps": 0,
        "weights_optimizer_checkpoint_replay_rng_unchanged": True,
        "claim_boundary": "Local gradients at final weights on predetermined old factual chunks, both replay distributions. Own frozen targets differ by model. Single-chunk norms are not real 32-chunk update norms. Off-policy probes and gradient signs do not establish causal training benefit or task-level performance."})


def run():
    write_new(AUDIT / "gradient_plan.json", {
        "schema": "d_shared_gradient_plan.v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "episodes_zero_based": EPISODES, "chunk_first_slots": OFFSETS, "chunks_per_replay": 8,
        "models": list(RUNS), "replay_sources": list(RUNS), "total_model_chunk_probes": 32,
        "selection": "fixed temporal coverage, no RNG and no outcome/loss filtering",
        "training_updates": 0, "environment_steps": 0,
        "interpretation": "diagnostic only; existing scientific learning rates and targets retained"})
    for action in ("extract", "probe"):
        for variant in RUNS:
            log = LOG / (action + "_" + variant + ".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            print("Starting " + action + " " + variant, flush=True)
            with log.open("x", encoding="utf-8") as stream:
                result = subprocess.run([sys.executable, "-u", "-B", "-X", "utf8", str(Path(__file__).resolve()),
                    "--worker", action, "--variant", variant], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError("diagnostic worker failed; preserve log: " + str(log))
    write_new(AUDIT / "gradient_completion.json", {"status": "PASS", "probe_count": 32,
        "optimizer_updates": 0, "environment_steps": 0, "all_source_weights_unchanged": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("extract", "probe"))
    parser.add_argument("--variant", choices=tuple(RUNS))
    args = parser.parse_args()
    if args.worker:
        if not args.variant:
            parser.error("worker requires variant")
        (export_replay if args.worker == "extract" else probe_variant)(args.variant)
    else:
        run()


if __name__ == "__main__":
    main()
