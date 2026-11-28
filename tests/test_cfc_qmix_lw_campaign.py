from dataclasses import asdict

import pytest

from src.cli import build_arg_parser, build_run_config_from_args
from src.evaluation import cfc_qmix_lw_expand
from src.evaluation.cfc_qmix_lw_report import evaluation_target
from src.training.cfc_qmix_lw_campaign import MODELS, STAGES, load_protocol, output_root, stage_configs


@pytest.fixture(scope="module")
def stages():
    return stage_configs("lw-unit-test", load_protocol())


def test_all_stages_use_fresh_destinations_and_the_same_scientific_settings(stages):
    assert len(stages) == 15
    assert [(model["label"], step) for model, step, _, _ in stages] == [
        (model, step) for model, _, _ in MODELS for step in STAGES
    ]
    assert len({config.artifact_paths()["final_checkpoint"] for _, _, config, _ in stages}) == 15
    for _, step, config, argv in stages:
        assert config.training.qmix.max_training_episodes * 500 == step
        assert config.seed == 42
        assert config.environment.uav_count == 4
        assert "--resume-from" not in argv
        assert "--warm-start-from" not in argv
        checkpoint = config.artifact_paths()["final_checkpoint"]
        assert "logs\\complexity\\cfc-qmix\\lw-unit-test" in checkpoint.replace("/", "\\")


@pytest.mark.parametrize("model", ("D-Shared", "D", "D-Fixed"))
def test_printed_cli_arguments_resolve_to_the_staged_identity(stages, model):
    _, _, expected, argv = next(row for row in stages if row[0]["label"] == model)
    parser = build_arg_parser()
    actual = build_run_config_from_args(parser.parse_args(argv[1:]))
    assert actual.config_hash == expected.config_hash
    assert actual.run_id == expected.run_id


@pytest.mark.parametrize(("condition", "changed"), (
    ("LW", set()),
    ("L", {"shadowing_correlation_distance_m"}),
    ("B", {"shadowing_correlation_distance_m", "arrival_probabilities"}),
))
def test_frozen_lw_target_changes_only_approved_environment_fields(stages, condition, changed):
    source = stages[0][2]
    target = evaluation_target(source, condition, load_protocol()["evaluation_seeds"])
    assert target.mode == "evaluation" and not target.training.formal_rl_enabled
    assert not target.evaluation.update_network
    before, after = asdict(source.environment), asdict(target.environment)
    assert {field for field, value in before.items() if after[field] != value} == changed
    assert (target.action, target.reward, target.reproducibility) == (
        source.action, source.reward, source.reproducibility,
    )


def test_unapproved_paths_and_eval_conditions_are_rejected(stages):
    with pytest.raises(ValueError, match="Batch ID"):
        output_root("lw-../escape")
    with pytest.raises(ValueError, match="No approved"):
        evaluation_target(stages[0][2], "W", (2026112000,))


def test_additional_block_preserves_the_primary_evaluation_protocol():
    original = load_protocol()
    extra = cfc_qmix_lw_expand.expanded_protocol(original)
    seeds = list(original["evaluation_seeds"]) + list(extra["evaluation_seeds"])
    assert seeds == list(range(2026112000, 2026112020))
    assert {key: value for key, value in original.items() if key != "evaluation_seeds"} == {
        key: value for key, value in extra.items() if key != "evaluation_seeds"
    }


def test_additional_runner_waits_for_primary_completion(monkeypatch, tmp_path):
    states = iter([
        {"status": "running", "last_observed_at_utc": cfc_qmix_lw_expand.utc_now()},
        {"status": "completed"},
    ])
    delays = []
    monkeypatch.setattr(cfc_qmix_lw_expand, "read_json", lambda _: next(states))
    monkeypatch.setattr(cfc_qmix_lw_expand.time, "sleep", delays.append)
    cfc_qmix_lw_expand.wait_for_first_evaluation(tmp_path)
    assert delays == [60]


def test_additional_runner_stops_on_primary_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(cfc_qmix_lw_expand, "read_json", lambda _: {"status": "failed"})
    with pytest.raises(RuntimeError, match="Primary experiment ended in failed"):
        cfc_qmix_lw_expand.wait_for_first_evaluation(tmp_path)
