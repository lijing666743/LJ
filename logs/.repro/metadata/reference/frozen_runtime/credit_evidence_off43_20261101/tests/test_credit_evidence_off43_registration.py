"""Pure configuration/authorization checks; no model loads or environment steps."""
import copy
from pathlib import Path

from src.config import load_run_config
from src.training.d_lr_campaign import ROOT, read_json, digest, source_fingerprints

AUDIT = ROOT / "metadata/audits/credit_evidence/20261031_off43"
OLD = ROOT / "metadata/audits/credit_evidence/20261031"
PROFILE = ROOT / "experiments/credit_evidence/20261031_off43/off-seed43-40k.json"
ON = ROOT / "experiments/credit_evidence/20261031/responsibility-seed43-40k.json"


def test_only_auxiliary_mode_and_outputs_change():
    off, on = read_json(PROFILE), read_json(ON)
    assert off["training"]["qmix"]["responsibility_td_supervision_mode"] == "responsibility_td_off_v1"
    off["training"]["qmix"]["responsibility_td_supervision_mode"] = on["training"]["qmix"]["responsibility_td_supervision_mode"]
    off["output"] = on["output"]
    assert off == on


def test_registered_budget_seed_and_full_original_structure():
    c = load_run_config(PROFILE)
    q = c.training.qmix
    assert c.seed == 43 and c.environment.episode_horizon == 500
    assert q.max_training_environment_steps == 40000 and q.max_training_episodes == 80
    assert q.checkpoint_interval_steps == 4000
    assert q.c_feature_backbone_mode == "shared_single_v1"
    assert q.c_feature_optimizer_mode == "legacy_route_scaled_v1"
    assert q.route_event_supervision_mode == "event_q_on_v1" and q.tx_pair_supervision_mode == "paired_q_on_v1"
    assert c.training.mappo.training_device == "cuda"


def test_outputs_do_not_overlap_active_arm_outputs():
    off = load_run_config(PROFILE)
    for name in ("logs_dir", "plots_dir", "dashboard_logs_dir"):
        target = (ROOT / getattr(off.output, name)).resolve()
        assert target.is_relative_to(ROOT) and "20261031_off43" in target.parts
        for arm in ("responsibility", "uniform"):
            c = load_run_config(ROOT / f"experiments/credit_evidence/20261031/{arm}-seed43-40k.json")
            old_target = (ROOT / getattr(c.output, name)).resolve()
            assert target != old_target and not target.is_relative_to(old_target) and not old_target.is_relative_to(target)


def test_additional40k_is_not_a_new120k_arm():
    a = read_json(AUDIT / "authorization.json")
    assert a["additional_production_real_steps"] == a["steps_per_arm"] == 40000
    assert a["predecessor_expected_factual_steps"] == 80000
    assert a["combined_seed43_budget"] == 80000 + 40000
    assert a["seed"] == 43 and a["additional_seeds_authorized"] is False
    assert a["initialization"] == "from_zero_original_shared_not_ON_or_Uniform_continuation"


def test_same_scene_protocol_and_no_midpoint_evaluation():
    a, protocol = read_json(AUDIT / "authorization.json"), read_json(OLD / "protocol.json")
    assert a["evaluation_scenes"] == protocol["scenes"] and len(a["evaluation_scenes"]) == 20
    assert a["actual_new_final_learned_policy_episodes"] == 20
    assert a["intermediate_frozen_evaluation"] is False
    assert a["source_edits_only_after_predecessor_exit_and_unlock"] is True
    assert a["predecessor_final_report_before_implementation"] is True


def test_existing_campaign_identity_is_preserved():
    pin = read_json(AUDIT / "predecessor_immutable_baseline.json")
    assert pin["source_sha256"] == read_json(OLD / "01_preflight.json")["source_sha256"]
    for name, key in (("authorization.json", "authorization_sha256"), ("protocol.json", "protocol_sha256"), ("01_preflight.json", "preflight_sha256")):
        assert digest(OLD / name) == pin[key]
    for path, expected in pin["production_configs"].items():
        assert digest(path) == expected
    state = read_json(OLD / "run_state.json")
    if state["status"] != "completed" or state.get("active_child_pid") is not None or (OLD / "campaign.lock").exists():
        repair = OLD / "recovery_20261101"
        if state.get("recovery_audit"):
            assert source_fingerprints() == read_json(repair / "01_preflight.json")["source_sha256"]
        elif state["status"] != "failed" or not (repair / "authorization.json").exists():
            assert source_fingerprints() == pin["source_sha256"]
        assert read_json(AUDIT / "handoff_state.json")["development_training_started"] is False


def test_new_configuration_has_a_pinned_identity():
    registration = read_json(AUDIT / "configuration_registration.json")
    assert digest(PROFILE) == registration["config_sha256"]
    assert load_run_config(PROFILE).config_hash == registration["config_hash"]
    assert registration["status"] == "REGISTERED_NOT_ENGINEERED_NOT_STARTED"
