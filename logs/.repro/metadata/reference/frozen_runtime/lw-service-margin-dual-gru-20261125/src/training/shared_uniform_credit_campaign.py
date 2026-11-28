"""One authorized 40k shared arm; periodic saves, no intermediate evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .d_lr_campaign import (ROOT, CampaignState, PROGRESS, digest, expected_updates,
                            publish, read_json, source_fingerprints, utc_now, workspace_path)
from .shared_uniform_credit_validation import validate_training_stage

ARM = "shared-uniform-credit"
MODE = "uniform_td_on_v1"
AUDIT = ROOT / "metadata/audits/ablations/20261030_shared_uniform_credit"
PROFILE_DIRECTORY = ROOT / "experiments/ablations/shared-uniform-credit/configs"
PROFILE = PROFILE_DIRECTORY / f"{ARM}-seed42-40k.json"
ORIGINAL = ROOT / "experiments/ablations/d-shared-backbone/configs/d-shared-seed42-40k.json"


def validate_config(config, *, production=True):
    q = config.training.qmix
    if (config.mode != "rl" or config.method_id != "c_feature_credit_qmix" or config.seed != 42
            or q.c_feature_backbone_mode != "shared_single_v1"
            or q.c_feature_optimizer_mode != "legacy_route_scaled_v1"
            or q.responsibility_td_supervision_mode != MODE
            or q.route_event_supervision_mode != "event_q_on_v1" or q.tx_pair_supervision_mode != "paired_q_on_v1"):
        raise ValueError("Shared responsibility-only source/structure/credit identity differs")
    if production:
        original, current = read_json(ORIGINAL), config.resolved_dict()
        from ..config import load_run_config
        on = load_run_config(ORIGINAL).resolved_dict()
        if current["training"]["qmix"].pop("responsibility_td_supervision_mode") != MODE:
            raise ValueError("Missing explicit supervision treatment")
        current["output"] = on["output"]
        if current != on:
            raise ValueError("Shared treatment changed science beyond responsibility supervision")
        if (q.max_training_environment_steps != 40000 or q.max_training_episodes != 80
                or q.checkpoint_interval_steps != 4000 or config.environment.episode_horizon != 500
                or config.training.mappo.training_device != "cuda"
                or tuple(config.evaluation.evaluation_seeds) != (1042, 1043, 1044, 1045, 1046)):
            raise ValueError("Only original shared seed42 CUDA40k is authorized")
        for key, prefix in (("logs_dir", "logs"), ("plots_dir", "plots"), ("dashboard_logs_dir", "dashboard_logs")):
            if workspace_path(getattr(config.output, key)) != ROOT / f"{prefix}/ablations/shared_uniform_credit/seed42/{ARM}/40k":
                raise ValueError("Shared production outputs must be isolated")


def check_preflight(config, audit):
    validate_config(config)
    proof, authorization = read_json(audit / "01_preflight.json"), read_json(audit / "authorization.json")
    if (proof.get("status") != "PASS" or proof.get("schema") != "shared_uniform_credit_preflight.v1"
            or proof.get("implementation_source_sha256") != source_fingerprints()
            or proof.get("config_hash") != config.config_hash or proof.get("config_file_sha256") != digest(PROFILE)):
        raise ValueError("Shared preflight/config/source identity is not PASS")
    for gate in ("regression", "config_parity", "default_parity", "cpu_restore", "cuda_restore", "final_only_pipeline"):
        if proof.get(gate) != "PASS":
            raise ValueError("Shared engineering gate missing: " + gate)
    if (authorization.get("new_development_real_steps_authorized") != 40000 or authorization.get("seed") != 42
            or authorization.get("additional_seeds_authorized") is not False
            or authorization.get("additional_experiments_authorized") is not False
            or authorization.get("intermediate_frozen_evaluation") is not False
            or authorization.get("final_frozen_checkpoint_steps") != [40000]
            or authorization.get("production_training_invocations") != 1
            or proof.get("authorization_sha256") != digest(audit / "authorization.json")):
        raise ValueError("Only one final-only Shared40k campaign is authorized")
    if not proof.get("evidence_sha256"):
        raise ValueError("Shared preflight lacks actual evidence")
    for relative, expected in proof["evidence_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError("Shared engineering evidence changed: " + relative)
    imported = read_json(audit / "source_import_validation.json")
    if imported.get("status") != "PASS" or imported.get("implementation_source_sha256") != source_fingerprints():
        raise ValueError("Actual frozen/current source import verification is not PASS")
    for relative, expected in imported["evidence_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError("Actual source verification artifact changed")
    from ..frozen_pre_shared_uniform_credit_runtime import verify_frozen_runtime
    verify_frozen_runtime(ROOT)
    from ..evaluation.shared_uniform_credit_final import load_reference
    load_reference(audit / "original_shared_credit_reference.json")
    return proof


def run_logged(arguments, path, state, *, config=None, progress_source="actual_uniform_training_console"):
    """Give the child a real file, avoiding a live chat/pipe dependency."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        child = subprocess.Popen([sys.executable, "-u", "-B", "-X", "utf8", *arguments],
            cwd=ROOT, env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","PYTHONUNBUFFERED":"1"}, stdout=output, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        state.update(active_child_pid=child.pid, active_console=str(path))
        with path.open(encoding="utf-8", errors="replace") as reader:
            while True:
                line = reader.readline()
                if line:
                    match = PROGRESS.search(line) if config is not None else None
                    if match:
                        epoch, _, step, rate, epsilon, loss, reward, done, generated = match.groups()
                        state.update(known_completed_epochs=int(epoch), known_completed_steps=int(step),
                            optimizer_updates=expected_updates(config, int(step)),
                            last_learning_rate=float(rate), last_epsilon=float(epsilon),
                            last_loss=None if loss == "None" else float(loss),
                            last_episode_reward=float(reward), last_episode_completed=int(done),
                            last_episode_generated=int(generated), progress_source=progress_source)
                elif child.poll() is not None:
                    break
                else:
                    time.sleep(0.5)
        code = child.wait()
        state.update(active_child_pid=None)
    if code:
        raise RuntimeError(f"Recovery child exited {code}: {path}")
    return path.read_text(encoding="utf-8")


def record_completed_docs(config, audit, *, readme=None):
    path = Path(readme or ROOT / "README.md")
    content = path.read_text(encoding="utf-8")
    marker = f"<!-- shared-uniform-credit-complete:{config.config_hash} -->"
    if marker in content:
        return
    first, separator, rest = content.partition("\n")
    relative = (audit / ARM / "stage_040000/04_comparison.json").relative_to(ROOT).as_posix()
    note = (f"\n{marker}\nShared均分信用TD seed42从零40k训练、最终单点20条冻结评估及三组信用比较已验收。"
            f"中途未评估，周期检查点保留；本轮均分信用对照预算结束，不增加seed或其他实验。见[最终比较]({relative})。\n\n")
    path.write_text(first + separator + note + rest, encoding="utf-8")


def run_campaign(config_path=PROFILE, audit=AUDIT):
    from ..config import load_run_config
    config, audit = load_run_config(config_path), workspace_path(audit)
    check_preflight(config, audit)
    initial = read_json(audit / "run_state.json")
    if initial.get("status") != "ready" or initial.get("development_training_started"):
        raise ValueError("Shared campaign already started or not ready; inspect without relaunch")
    lock = audit / "campaign.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    state, started = CampaignState(audit / "run_state.json"), False
    try:
        if any(Path(path).exists() for path in config.artifact_paths().values()):
            raise FileExistsError("Shared production artifacts already exist; preserve")
        stage = audit / ARM / "stage_040000"
        stage.mkdir(parents=True, exist_ok=False)
        console = ROOT / f"logs/ablations/shared_uniform_credit/seed42/{ARM}/40k_console"
        state.update(status="running", phase="CUDA_training", development_training_started=True,
            campaign_pid=os.getpid(), started_training_at_utc=utc_now(), current_stage_target=40000,
            config_path=str(Path(config_path).resolve()), config_hash=config.config_hash,
            arm_initialization="from_zero_original_Shared_not_old_checkpoint", training_invocations=1,
            known_completed_steps=0, known_completed_epochs=0, optimizer_updates=0,
            intermediate_frozen_evaluation=False, final_frozen_checkpoint_steps=[40000])
        started = True
        state.start()
        output = run_logged(["main.py", "--config", str(config_path)], console / "training_console.log", state, config=config)
        if "status=completed" not in output or "status=failed" in output:
            raise ValueError("Shared40k training did not complete")
        state.update(phase="training_validation")
        proof = validate_training_stage(config, 40000)
        proof.update(schema="shared_uniform_credit_training.v1", initialization="from_zero_original_Shared",
                     intermediate_frozen_evaluation=False)
        publish(stage / "02_training_validation.json", proof)
        state.update(phase="CPU_final_frozen_evaluation", known_completed_steps=40000, known_completed_epochs=80,
                     optimizer_updates=proof["optimizer_updates"], training_validation="PASS")
        run_logged(["-m", "src.evaluation.shared_uniform_credit_final", "--config", str(config_path),
                    "--audit-directory", str(audit)], console / "final_evaluation_console.log", state)
        evaluation, comparison = read_json(stage / "03_evaluation_validation.json"), read_json(stage / "04_comparison.json")
        if (evaluation.get("status") != "PASS" or evaluation.get("network_updates") != 0
                or evaluation.get("training_calls") != 0 or evaluation.get("total_records") != 20
                or evaluation.get("new_checkpoint_steps") != [40000] or comparison.get("status") != "PASS"):
            raise ValueError("Shared final-only evaluation/comparison did not pass")
        record_completed_docs(config, audit)
        state.update(status="completed", phase="completed", ended_at_utc=utc_now(), factual_steps_total=40000,
            final_training_validation="PASS", final_evaluation_validation="PASS", comparison_path=str(stage / "04_comparison.json"),
            comparison_csv=comparison["comparison_csv"], no_more_training_authorized=True)
        print("Shared-UniformCredit seed42 40k complete; only final40k evaluated", flush=True)
    except BaseException as exc:
        if started:
            active = read_json(state.path).get("active_child_pid")
            state.update(status="failed", failed_phase=read_json(state.path).get("phase"), phase="failed",
                         error=str(exc), ended_at_utc=utc_now(), recovery="Preserved; no automatic restart or process action",
                         child_may_still_be_active=active is not None)
        raise
    finally:
        state.close()
        if read_json(state.path).get("active_child_pid") is None:
            lock.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROFILE))
    parser.add_argument("--audit-directory", default=str(AUDIT))
    args = parser.parse_args(argv)
    run_campaign(args.config, Path(args.audit_directory))


if __name__ == "__main__":
    main()
