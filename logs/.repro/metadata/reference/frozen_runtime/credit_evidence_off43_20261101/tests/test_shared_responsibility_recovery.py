"""Recovery safety checks and real short CPU continuity; no production run.

Console-only child processes below emit explicit synthetic progress fixtures.
The final test collects real short-environment transitions in pytest's tempdir.
Neither kind of fixture is an experimental 605-task performance result.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.models.qmix_continuation import CONTINUITY_KEYS, QMIXContinuationTrainer, state_digest
from src.models.qmix_trainer import QMIXTrainer, checkpoint_bytes
from src.training import shared_responsibility_recovery as recovery
from tests.test_d_event_credit import config, single_thread


def test_original_source_guard_accepts_only_explicit_new_wrapper():
    expected = {"src/models/qmix_trainer.py": "original-science", "main.py": "original-entry"}
    current = {**expected, "src/training/shared_responsibility_recovery.py": "new-wrapper"}
    before_expected, before_current = dict(expected), dict(current)
    recovery.validate_original_sources(
        expected, current, {"src/training/shared_responsibility_recovery.py"})
    assert expected == before_expected and current == before_current


@pytest.mark.parametrize("mutation", ["changed", "missing", "unexpected"])
def test_original_source_guard_rejects_changed_missing_or_unapproved_source(mutation):
    expected = {"main.py": "old-entry", "src/models/qmix_trainer.py": "old-science"}
    current = dict(expected)
    if mutation == "changed":
        current["src/models/qmix_trainer.py"] = "changed-science"
    elif mutation == "missing":
        del current["main.py"]
    else:
        current["src/unapproved.py"] = "unapproved"
    with pytest.raises(ValueError):
        recovery.validate_original_sources(expected, current, {"src/training/shared_responsibility_recovery.py"})


def test_claim_once_preserves_first_claim_and_rejects_duplicate(tmp_path):
    path = tmp_path / "training_started.json"
    first = {"pid": 123, "purpose": "explicit synthetic unit fixture"}
    recovery.claim_once(path, first)
    before = path.read_bytes()
    assert json.loads(before) == first
    with pytest.raises(FileExistsError):
        recovery.claim_once(path, {"pid": 456})
    assert path.read_bytes() == before


class RecordingState:
    def __init__(self):
        self.values = {}
        self.updates = []

    def update(self, **values):
        self.values.update(values)
        self.updates.append(dict(values))


def test_file_logged_child_retains_utf8_and_observed_progress(config, tmp_path):
    state = RecordingState()
    path = tmp_path / "console.log"
    # This is a subprocess fixture, not a real training-progress receipt.
    code = ("print('明确的单元测试控制台', flush=True); "
            "print('epoch=1/8 steps=32 lr=0.0003 eps=0.9991 loss=0.75 "
            "reward=-1.5 done=1/5', flush=True)")
    output = recovery.run_file_logged(["-c", code], path, state, config=config)
    text = path.read_text(encoding="utf-8")
    assert output == text
    assert "明确的单元测试控制台" in text
    assert "epoch=1/8 steps=32" in text
    assert state.values["known_completed_steps"] == 32
    assert state.values["known_completed_epochs"] == 1
    assert state.values["optimizer_updates"] == 7
    assert state.values["active_child_pid"] is None


def test_file_logged_child_failure_is_preserved_without_restart(tmp_path):
    state = RecordingState()
    path, marker = tmp_path / "failed_console.log", tmp_path / "invocations.txt"
    code = ("from pathlib import Path; "
            f"p=Path({str(marker)!r}); "
            "p.write_text(p.read_text()+'called\\n' if p.exists() else 'called\\n'); "
            "print('explicit failing child fixture', flush=True); raise SystemExit(7)")
    with pytest.raises(RuntimeError):
        recovery.run_file_logged(["-c", code], path, state)
    assert "explicit failing child fixture" in path.read_text(encoding="utf-8")
    assert marker.read_text() == "called\n"
    assert state.values["active_child_pid"] is None


def test_file_logged_refuses_old_console_before_child_starts(tmp_path):
    path, marker = tmp_path / "existing_console.log", tmp_path / "must_not_exist.txt"
    path.write_text("preserved original console\n", encoding="utf-8")
    before = path.read_bytes()
    code = f"from pathlib import Path; Path({str(marker)!r}).write_text('unexpected')"
    with pytest.raises(FileExistsError):
        recovery.run_file_logged(["-c", code], path, RecordingState())
    assert path.read_bytes() == before
    assert not marker.exists()


def test_actual_shared_off_periodic_resume_matches_continuous_full_state(config, tmp_path):
    short = replace(config, environment=replace(config.environment, episode_horizon=4),
        training=replace(config.training, qmix=replace(config.training.qmix,
            c_feature_backbone_mode="shared_single_v1",
            responsibility_td_supervision_mode="responsibility_td_off_v1",
            recurrent_sequence_length_slots=2, sequence_batch_size=2,
            max_training_environment_steps=16, max_training_episodes=4,
            checkpoint_interval_steps=8, target_update_interval_updates=2)))
    short.validate()
    continuous = QMIXTrainer(short)
    continuous.train()
    interrupted = QMIXTrainer(short)
    interrupted.train(stop_after_episodes=2)
    assert interrupted.steps == 8 and interrupted.learner.updates == 3
    assert interrupted.learner.optimizer.state_dict()["state"]
    assert interrupted.replay.sequences and interrupted.replay.credit_records
    checkpoint = tmp_path / "actual_short_step_000008.pt"
    checkpoint.write_bytes(checkpoint_bytes(interrupted.payload("periodic")))
    before = checkpoint.read_bytes()
    resumed = QMIXContinuationTrainer.from_checkpoint(short, checkpoint)
    proof = resumed.restore_verification
    assert proof["source_steps"] == 8 and proof["source_optimizer_updates"] == 3
    assert proof["environment_steps_executed"] == proof["optimizer_updates_executed"] == 0
    original_state = {key: interrupted.payload("periodic")[key] for key in CONTINUITY_KEYS}
    restored_state = {key: resumed.payload("periodic")[key] for key in CONTINUITY_KEYS}
    assert state_digest(original_state) == state_digest(restored_state)
    resumed.train()
    continuous_state = {key: continuous.payload("final")[key] for key in CONTINUITY_KEYS}
    resumed_state = {key: resumed.payload("final")[key] for key in CONTINUITY_KEYS}
    assert state_digest(continuous_state) == state_digest(resumed_state)
    assert resumed.steps == 16 and resumed.learner.updates == 7
    assert all(row["responsibility_optimized_loss"] == row["responsibility_applied_samples"] == 0
               for row in resumed.updates)
    assert checkpoint.read_bytes() == before


@pytest.fixture
def recovery_pipeline(config, tmp_path, monkeypatch):
    """Explicit temporary orchestration fixture; never real campaign evidence."""
    audit = tmp_path / "unit_audit"
    directory = audit / "unit_recovery"
    directory.mkdir(parents=True)
    stage = audit / recovery.ARM / "stage_040000"
    stage.mkdir(parents=True)
    checkpoint = tmp_path / "unit_periodic.pt"
    checkpoint.write_text("not a model; explicit unit fixture", encoding="utf-8")
    lock = audit / "campaign.lock"
    lock.write_text("original-unit-owner", encoding="ascii")
    state_path = audit / "run_state.json"
    state_path.write_text(json.dumps({"status": "running", "phase": "CUDA_training",
        "known_completed_steps": 6000, "active_child_pid": 11664}), encoding="utf-8")
    fixture_hash = "explicit-unit-hash"
    ready = {"status": "PASS", "config_hash": config.config_hash, "checkpoint": str(checkpoint),
        **{key: fixture_hash for key in ("authorization_sha256", "restore_validation_sha256",
            "incident_validation_sha256", "recovery_source_sha256", "checkpoint_sha256")}}
    (directory / "ready.json").write_text(json.dumps(ready), encoding="utf-8")
    (directory / "incident_validation.json").write_text(json.dumps({
        "preserved_original_files": {str(lock): {"sha256": fixture_hash}},
        "fixture": "explicit unit orchestration only"}), encoding="utf-8")
    calls, states, validations, docs = [], [], [], []
    fixture = SimpleNamespace(audit=audit, directory=directory, stage=stage, checkpoint=checkpoint,
        lock=lock, state_path=state_path, calls=calls, states=states, validations=validations,
        docs=docs, fail_training=False)

    class LocalState:
        def __init__(self, path):
            self.path = Path(path)
            self.started = self.closed = False
            states.append(self)

        def update(self, **changes):
            value = json.loads(self.path.read_text(encoding="utf-8"))
            value.update(changes)
            self.path.write_text(json.dumps(value), encoding="utf-8")

        def start(self):
            self.started = True

        def close(self):
            self.closed = True

    def publish_fixture(path, payload):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump({**payload, "fixture": "unit orchestration only"}, stream)

    def execute(arguments, path, state, *, config=None):
        calls.append(list(arguments))
        Path(path).write_text("explicit mocked child fixture\n", encoding="utf-8")
        if arguments[0] == "main.py":
            if fixture.fail_training:
                raise RuntimeError("injected unit training failure")
            return "status=completed"
        assert arguments[:2] == ["-m", "src.evaluation.shared_responsibility_final"]
        publish_fixture(stage / "03_evaluation_validation.json", {"status": "PASS",
            "network_updates": 0, "training_calls": 0, "total_records": 20,
            "new_checkpoint_steps": [40000]})
        publish_fixture(stage / "04_comparison.json", {"status": "PASS",
            "comparison_csv": str(tmp_path / "explicit_unit_fixture.csv")})
        return "status=completed"

    def validate_stage(config, step, **kwargs):
        validations.append((step, kwargs))
        return {"status": "PASS", "fixture": "unit validator stub"}

    monkeypatch.setattr("src.config.load_run_config", lambda _: config)
    monkeypatch.setattr(recovery, "PROFILE", tmp_path / "explicit_unit_config.json")
    monkeypatch.setattr(recovery, "AUDIT", audit)
    monkeypatch.setattr(recovery, "validate_config", lambda _: None)
    monkeypatch.setattr(recovery, "check_sources_and_evidence", lambda *_: None)
    monkeypatch.setattr(recovery, "verify_no_other_owner", lambda: {"fixture": "no real OS query"})
    monkeypatch.setattr(recovery, "digest", lambda _: fixture_hash)
    monkeypatch.setattr(recovery, "CampaignState", LocalState)
    monkeypatch.setattr(recovery, "run_file_logged", execute)
    monkeypatch.setattr(recovery, "validate_final_prefix", lambda *_: {"status": "PASS", "prefix_exact": True})
    monkeypatch.setattr(recovery, "validate_training_stage", validate_stage)
    monkeypatch.setattr(recovery, "publish", publish_fixture)
    monkeypatch.setattr(recovery, "record_completed_docs", lambda *args: docs.append(args))
    return fixture


def test_recovery_pipeline_runs_one_exact_resume_then_final_only_evaluation(recovery_pipeline):
    fixture = recovery_pipeline
    recovery.run_recovery(fixture.directory)
    assert len(fixture.calls) == 2
    train, evaluate = fixture.calls
    assert train[0] == "main.py"
    assert train[train.index("--resume-from") + 1] == str(fixture.checkpoint)
    assert "--extend-training-budget" not in train and "--check-resume" not in train
    assert evaluate[:2] == ["-m", "src.evaluation.shared_responsibility_final"]
    assert fixture.validations == [(40000, {})]
    saved = json.loads(fixture.state_path.read_text(encoding="utf-8"))
    assert saved["status"] == "completed" and saved["factual_steps_total"] == 40000
    assert saved["training_invocations"] == 2 and saved["exact_periodic_resume"] is True
    assert (fixture.stage / "02_training_validation.json").is_file()
    assert (fixture.directory / "original_campaign.lock").read_text() == "original-unit-owner"
    assert not fixture.lock.exists()
    assert len(fixture.docs) == 1
    assert fixture.states[0].started and fixture.states[0].closed


def test_recovery_pipeline_duplicate_claim_never_starts_training(recovery_pipeline):
    fixture = recovery_pipeline
    claim = fixture.directory / "recovery_started.json"
    claim.write_text('{"fixture":"prior unit claim"}', encoding="utf-8")
    original_claim, original_lock = claim.read_bytes(), fixture.lock.read_bytes()
    original_state = fixture.state_path.read_bytes()
    with pytest.raises(FileExistsError):
        recovery.run_recovery(fixture.directory)
    assert fixture.calls == fixture.validations == fixture.docs == fixture.states == []
    assert claim.read_bytes() == original_claim and fixture.lock.read_bytes() == original_lock
    assert fixture.state_path.read_bytes() == original_state


def test_recovery_pipeline_training_failure_is_preserved_without_evaluation(recovery_pipeline):
    fixture = recovery_pipeline
    fixture.fail_training = True
    with pytest.raises(RuntimeError, match="injected unit training failure"):
        recovery.run_recovery(fixture.directory)
    assert len(fixture.calls) == 1 and fixture.calls[0][0] == "main.py"
    assert fixture.validations == fixture.docs == []
    saved = json.loads(fixture.state_path.read_text(encoding="utf-8"))
    assert saved["status"] == saved["phase"] == "failed"
    assert "injected unit training failure" in saved["error"]
    assert (fixture.directory / "training_console.log").read_text() == "explicit mocked child fixture\n"
    assert (fixture.directory / "recovery_started.json").is_file()
    assert (fixture.directory / "original_campaign.lock").is_file()
    assert not (fixture.stage / "02_training_validation.json").exists()
    assert not (fixture.stage / "03_evaluation_validation.json").exists()
    assert fixture.states[0].closed
