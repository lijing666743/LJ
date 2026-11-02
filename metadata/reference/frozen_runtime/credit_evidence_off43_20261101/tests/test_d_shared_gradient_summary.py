"""Summary arithmetic and structural rejection without loading a model."""
import copy

import pytest

from src.diagnostics.d_shared_gradient_summary import summarize_rows, structural_checks


def row(cosine=.5, event=2., base=4., episode=0):
    norms = {"team": 1., "responsibility": 2., "route_event": event, "task_value": 0., "tx_pair": 0.}
    return {"model_variant": "D", "replay_source": "Shared", "episode": episode, "first_slot": 128,
        "rebuilt_hidden_dimension": 256, "gradient_sum_matches_full_backward": True,
        "groups": {"route_encoder": {"route_vs_base": {"cosine": cosine, "first_norm": event, "second_norm": base,
                    "dot": 0. if cosine is None else cosine * event * base}, "weighted_loss_gradient_norms": norms},
                   "main_encoder": {"weighted_loss_gradient_norms": {**norms, "route_event": 0.}}}}


def test_summary_is_chunk_mean_and_counts_signs_with_undefined_zero():
    rows = [row(.5), row(-.25, episode=26), row(None, event=0., episode=79)]
    result = summarize_rows(rows)[0]
    assert result["chunks"] == 3 and result["valid_cosines"] == 2
    assert result["route_vs_team_and_responsibility_cosine_mean"] == pytest.approx(.125)
    assert result["negative_cosine_chunks"] == 1
    assert result["event_over_base_norm_ratio_median"] == pytest.approx(.5)
    assert structural_checks(rows)


@pytest.mark.parametrize("case", ["duplicate", "nonfinite", "invalid_cosine"])
def test_summary_rejects_invalid_data(case):
    value = row()
    if case == "duplicate":
        values = [value, copy.deepcopy(value)]
    else:
        value["groups"]["route_encoder"]["route_vs_base"]["cosine"] = float("nan") if case == "nonfinite" else 2.
        values = [value]
    with pytest.raises(ValueError):
        summarize_rows(values)


@pytest.mark.parametrize("case", ["private_value_leak", "route_main_leak", "wrong_hidden"])
def test_structure_check_rejects_impossible_gradient_paths(case):
    value = row()
    if case == "private_value_leak":
        value["groups"]["route_encoder"]["weighted_loss_gradient_norms"]["task_value"] = .01
    elif case == "route_main_leak":
        value["groups"]["main_encoder"]["weighted_loss_gradient_norms"]["route_event"] = .01
    else:
        value["rebuilt_hidden_dimension"] = 128
    with pytest.raises(ValueError):
        structural_checks([value])
