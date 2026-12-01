"""Summarize measured fixed-replay gradients without model/environment imports."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "metadata/audits/ablations/20261024_d_shared_diagnostics"
CSV = ROOT / "dashboard_logs/diagnostics/d_shared_20261024/D_vs_DShared_fixed_replay_gradients.csv"


def summarize_rows(rows):
    grouped = {}
    identities = set()
    for row in rows:
        key = row["model_variant"], row["replay_source"]
        identity = (*key, row["episode"], row["first_slot"])
        if identity in identities:
            raise ValueError("duplicate diagnostic chunk")
        identities.add(identity)
        group = "route_encoder" if row["model_variant"] == "D" else "main_encoder"
        values = row["groups"][group]["route_vs_base"]
        for name in ("first_norm", "second_norm", "dot", "cosine"):
            value = values[name]
            if value is not None and not math.isfinite(value):
                raise ValueError("nonfinite gradient diagnostic")
        cosine = values["cosine"]
        if cosine is not None and not -1 <= cosine <= 1:
            raise ValueError("invalid cosine")
        grouped.setdefault(key, []).append((values, row))
    result = []
    for (model, source), samples in sorted(grouped.items()):
        valid = [v["cosine"] for v, _ in samples if v["cosine"] is not None]
        ratios = [v["first_norm"] / v["second_norm"] for v, _ in samples if v["second_norm"] > 0]
        result.append({"model_variant": model, "replay_source": source,
            "encoder_group": "route_encoder" if model == "D" else "main_encoder",
            "chunks": len(samples), "valid_cosines": len(valid),
            "route_vs_team_and_responsibility_cosine_mean": mean(valid) if valid else None,
            "negative_cosine_chunks": sum(c < 0 for c in valid),
            "route_event_encoder_gradient_norm_median": median(v["first_norm"] for v, _ in samples),
            "base_encoder_gradient_norm_median": median(v["second_norm"] for v, _ in samples),
            "event_over_base_norm_ratio_median": median(ratios) if ratios else None,
            "nonzero_route_event_chunks": sum(v["first_norm"] > 0 for v, _ in samples)})
    return result


def structural_checks(rows):
    for row in rows:
        groups = row["groups"]
        for encoder in ("main_encoder", "route_encoder"):
            if encoder not in groups:
                continue
            norms = groups[encoder]["weighted_loss_gradient_norms"]
            if norms["task_value"] != 0 or norms["tx_pair"] != 0:
                raise ValueError("private auxiliary loss unexpectedly reaches an encoder")
        if row["model_variant"] == "D" and groups["main_encoder"]["weighted_loss_gradient_norms"]["route_event"] != 0:
            raise ValueError("dual Route event unexpectedly reaches Main encoder")
        expected = 256 if row["model_variant"] == "D" else 128
        if row["rebuilt_hidden_dimension"] != expected or not row["gradient_sum_matches_full_backward"]:
            raise ValueError("hidden state or gradient decomposition differs")
    return True


def main():
    paths = [AUDIT / ("gradient_" + variant + ".json") for variant in ("D", "Shared")]
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    completion = json.loads((AUDIT / "gradient_completion.json").read_text(encoding="utf-8"))
    plan = json.loads((AUDIT / "gradient_plan.json").read_text(encoding="utf-8"))
    if completion["status"] != "PASS" or any(r["status"] != "PASS" or not r["weights_optimizer_checkpoint_replay_rng_unchanged"] for r in reports):
        raise ValueError("underlying actual gradient run has not passed")
    rows = [row for report in reports for row in report["probes"]]
    expected = {(model, source, episode, offset) for model in plan["models"] for source in plan["replay_sources"]
                for episode in plan["episodes_zero_based"] for offset in plan["chunk_first_slots"]}
    actual = {(r["model_variant"], r["replay_source"], r["episode"], r["first_slot"]) for r in rows}
    if len(rows) != 32 or actual != expected:
        raise ValueError("actual probe coverage differs from the predeclared plan")
    structural_checks(rows)
    summaries = summarize_rows(rows)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=tuple(summaries[0]))
    writer.writeheader(); writer.writerows(summaries)
    evidence = {"schema": "d_shared_gradient_summary.v1", "status": "PASS", "probe_count": len(rows),
        "summary": summaries, "structural_gradient_checks": "PASS", "optimizer_updates": 0, "environment_steps": 0,
        "source_files_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "learning_rate_groups": {r["model_variant"]: r["learning_rate_groups"] for r in reports},
        "claim_boundary": "Eight deterministic chunks per factual donor and model, no outcome selection. Cosines are local raw-gradient relations, not Adam update directions or causal training effects. Targets remain each frozen model's own targets."}
    JSON = AUDIT / "gradient_summary.json"
    if CSV.exists() or JSON.exists():
        raise FileExistsError("refusing to overwrite diagnostic summary")
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with CSV.open("x", encoding="utf-8-sig", newline="") as stream:
        stream.write(output.getvalue())
    evidence["csv_sha256"] = hashlib.sha256(CSV.read_bytes()).hexdigest()
    evidence["summary_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with JSON.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(evidence["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
