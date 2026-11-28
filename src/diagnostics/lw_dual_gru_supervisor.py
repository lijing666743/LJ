"""Keep the two authorized LW stages in order and record bounded recovery."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from lw_dual_gru_campaign import FIRST, OUT, SECOND, actual_launch, candidate_preflight, digest, event, read, verify_runtime, write


def local_time():
    return datetime.now().astimezone().isoformat()


def latest_steps(stdout):
    if not Path(stdout).is_file():
        return 0
    content = Path(stdout).read_text(encoding="utf-8", errors="replace")
    steps = re.findall(r"^epoch=\d+/80 steps=(\d+)", content, re.MULTILINE)
    return int(steps[-1]) if steps else 0


def active_training_progress(key, pre, stdout, previous):
    available = [Path(path) for path in pre["checkpoints"] if Path(path).is_file()]
    checkpoint = str(available[-1]) if available else None
    steps = latest_steps(stdout)
    if checkpoint != previous:
        event("training_checkpoint_observed", model=key, steps=steps, latest_checkpoint=checkpoint)
    return checkpoint


def run_training(key, pre, runtime, *, resume=None):
    attempt = "recovery." if resume is not None else ""
    launch = actual_launch(pre, attempt + "launch.json")
    ended = actual_launch(pre, attempt + "exit.json")
    stdout = actual_launch(pre, attempt + "training.stdout.log")
    stderr = actual_launch(pre, attempt + "training.stderr.log")
    args = pre["manual_train_command"]
    if resume is not None:
        args = [*args, "--resume-from", str(resume)]
    elif key == SECOND:
        stage1 = candidate_preflight(FIRST)
        required = sum(Path(path).stat().st_size for path in stage1["checkpoints"])
        required += Path(stage1["artifact_paths"]["final_checkpoint"]).stat().st_size + 1024**3
        if shutil.disk_usage(OUT).free < required:
            raise OSError("Disk free space cannot hold the candidate checkpoint series")
        show = subprocess.run([*args,"--show-config"],cwd=runtime,check=True,
                              capture_output=True,text=True,encoding="utf-8")
        effective = json.loads(show.stdout)
        assert effective["_metadata"]["config_hash"] == pre["config_hash"] and effective["mode"] == "rl"
        assert effective["_metadata"]["run_id"] == pre["run_id"]
        expected = [Path(p) for p in pre["checkpoints"]]
        expected.extend(Path(pre["artifact_paths"][k]) for k in ("config_snapshot","raw_metrics","aggregate_metrics","dashboard_csv","dashboard_png"))
        if any(path.exists() for path in expected):
            raise FileExistsError("The new training output identity is already in use")
        actual_launch(pre,"run.claim").touch(exist_ok=False)
    if launch.exists() or ended.exists():
        raise FileExistsError("The training attempt already has a launch or exit record")
    with stdout.open("x",encoding="utf-8") as out, stderr.open("x",encoding="utf-8") as err:
        process = subprocess.Popen(args,cwd=runtime,stdout=out,stderr=err)
        write(launch, {
            "run_id":pre["run_id"],"config_hash":pre["config_hash"],"profile":pre["profile"],
            "runtime_path":str(runtime),"pid":process.pid,"started_local":local_time(),
            "stdout":str(stdout),"stderr":str(stderr),"arguments":args,
            "initialization":"same_run_checkpoint" if resume else "fresh",
        })
        event("training_launched",model=key,pid=process.pid,profile=pre["profile"],
              from_checkpoint=str(resume) if resume else None)
        recent = None
        while process.poll() is None:
            recent = active_training_progress(key,pre,stdout,recent)
            time.sleep(15)
        result = {"run_id":pre["run_id"],"pid":process.pid,"exit_code":process.returncode,"ended_local":local_time()}
        write(ended,result)
    event("training_exited",model=key,exit_code=result["exit_code"],log=str(stdout),steps=latest_steps(stdout))
    return result


def wait_existing(key, pre, *, recovery=False):
    attempt = "recovery." if recovery else ""
    launch = read(actual_launch(pre, attempt + "launch.json"))
    if launch["run_id"] != pre["run_id"] or launch["config_hash"] != pre["config_hash"]:
        raise ValueError("Active training identity differs from its preflight")
    stdout = Path(launch["stdout"])
    exit_path = actual_launch(pre, attempt + "exit.json")
    recent = None
    while True:
        if exit_path.exists():
            try:
                return read(exit_path)
            except (json.JSONDecodeError, PermissionError):
                time.sleep(1)
                continue
        recent = active_training_progress(key,pre,stdout,recent)
        if stdout.is_file() and time.time() - stdout.stat().st_mtime > 90*60:
            raise RuntimeError(f"Training log is stale and exit cannot be confirmed for {key}")
        time.sleep(20)


def ensure_training(key):
    pre = candidate_preflight(key)
    runtime = verify_runtime(pre)
    if pre["status"] != "PASS":
        raise ValueError("Recorded engineering preflight did not pass")
    if actual_launch(pre,"recovery.launch.json").exists():
        result = wait_existing(key,pre,recovery=True)
    elif actual_launch(pre,"launch.json").exists():
        result = wait_existing(key,pre)
    elif key == SECOND:
        result = run_training(key,pre,runtime)
    else:
        raise FileNotFoundError("First-round training should already be registered")
    if result["exit_code"] == 0:
        return
    if actual_launch(pre,"recovery.launch.json").exists():
        raise RuntimeError(f"Single same-run recovery has already been used for {key}")
    if Path(pre["artifact_paths"]["final_checkpoint"]).exists():
        raise RuntimeError(f"Training exited after publishing a final checkpoint for {key}; preserve the existing outputs")
    periodic = [Path(p) for p in pre["checkpoints"][:-1] if Path(p).is_file()]
    if not periodic:
        raise FileNotFoundError(f"No periodic checkpoint is present for {key}")
    checkpoint = periodic[-1]
    attempt_log = actual_launch(pre,"recovery.restore_check.log")
    check = [*pre["manual_train_command"],"--resume-from",str(checkpoint),"--check-resume"]
    checksum = digest(checkpoint)
    with attempt_log.open("x",encoding="utf-8") as stream:
        subprocess.run(check,cwd=runtime,stdout=stream,stderr=subprocess.STDOUT,check=True)
    output = attempt_log.read_text(encoding="utf-8")
    if "resume_check_passed" not in output or '"replayed_environment_steps": 0' not in output or digest(checkpoint) != checksum:
        raise ValueError(f"No verified complete state to recover for {key}")
    event("training_restore_verified",model=key,path=str(checkpoint),sha256=checksum,receipt=str(attempt_log))
    if run_training(key,pre,runtime,resume=checkpoint)["exit_code"] != 0:
        raise RuntimeError(f"Single same-run recovery did not complete for {key}")


def run_round(index):
    receipt = OUT / f"round{index}_comparison.json"
    if receipt.exists():
        assert read(receipt)["status"] == "PASS"
        return
    command = Path(__file__).with_name("lw_dual_gru_campaign.py")
    for attempt in ("","_retry1"):
        log = OUT / f"round{index}_driver{attempt}.log"
        if log.exists():
            continue
        with log.open("x",encoding="utf-8") as stream:
            result = subprocess.run([sys.executable,"-B","-u","-X","utf8",str(command),"round",str(index)],
                                    stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode == 0 and read(receipt)["status"] == "PASS":
            return
        event("round_driver_failed",round=index,log=str(log),exit_code=result.returncode)
        detail = log.read_text(encoding="utf-8",errors="replace")
        if "CalledProcessError" not in detail:
            break
    raise RuntimeError(f"Round {index} could not produce a verified comparison")


def proceed_decision():
    path = OUT / "round1_continuation_decision.json"
    if path.exists():
        return read(path)["proceed"]
    round1 = read(OUT / "round1_comparison.json")
    candidate, shared = [round1["summary"][name] for name in (FIRST,"shared")]
    paired = next(v for v in round1["contrasts"] if v["candidate"]==FIRST and v["reference"]=="shared")
    trigger = paired["difference_pp"] >= -2
    urgency = {}
    for name,c in candidate["deadline_budget_outcomes"].items():
        b = shared["deadline_budget_outcomes"][name]
        if sum(c.values()) != sum(b.values()):
            raise ValueError("Exogenous urgency groups do not have equal denominators")
        urgency[name] = c.get("done",0)-b.get("done",0)
    delay_ratio = candidate["completed_delay_ms"]/shared["completed_delay_ms"]
    energy_ratio = candidate["energy_per_completed_j"]/shared["energy_per_completed_j"]
    substantial_secondary = (delay_ratio >= 1.15 and energy_ratio >= 1.15) or max(delay_ratio,energy_ratio) >= 1.25
    broad_deficit = paired["ci95_high_pp"] <= -2 and paired["losses"] >= 8 and all(v<=0 for v in urgency.values())
    audit = read(OUT / f"{FIRST}_training.json")
    history = read(audit["artifact_paths"]["aggregate_metrics"])["episodes"]
    early = sum(row["completed"] for row in history[:16])/sum(row["generated"] for row in history[:16])
    late = sum(row["completed"] for row in history[-16:])/sum(row["generated"] for row in history[-16:])
    work = read(OUT.parent / "lw_route_margin_coverage_20261124.json")
    margin_basis = "sources" in work and len(work["sources"]) == 2
    proceed = not substantial_secondary and (trigger or (not broad_deficit and late > early and margin_basis))
    decision = {
        "proceed":proceed,"first_round_gap_pp":paired["difference_pp"],"case":"A" if paired["difference_pp"]>0 else "B" if trigger else "C",
        "rate_early_exploratory":early,"rate_late_exploratory":late,
        "deadline_budget_on_time_count_difference":urgency,"delay_ratio":delay_ratio,"energy_ratio":energy_ratio,
        "substantial_secondary_regression":substantial_secondary,"broad_clear_completion_deficit":broad_deficit,
        "prior_service_margin_coverage_present":margin_basis,
        "rule":"A/B proceed given secondary checks. C also requires late training improvement and service-margin evidence, with no broad clear deficit.",
        "severity_markers":"Secondary ratios are engineering screens. Broad clear deficit requires upper paired limit at most -2 pp, at least eight scene losses and no deadline-budget subgroup lead.",
    }
    write(path,decision)
    event("round1_continuation_decided",**decision)
    return proceed


def main():
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    # The claim protects against a second live supervisor. Recovery of the
    # supervisor uses the immutable per-stage proofs and a fresh claim name.
    claim = OUT / "supervisor.claim"
    claim.touch(exist_ok=False)
    event("supervisor_started",pid=os.getpid())
    try:
        ensure_training(FIRST)
        run_round(1)
        if not proceed_decision():
            event("stopped_after_first_round",reason="recorded continuation condition")
            return
        ensure_training(SECOND)
        run_round(2)
        event("experiments_completed",rounds=2,scope="approved LW experiments")
    except BaseException as exc:
        event("stopped_with_error",error=str(exc))
        raise


if __name__=="__main__":
    main()
