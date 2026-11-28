"""Protect unchanged reductions, missing attempts, and checkpoint completeness."""
import math
import pytest

from src.evaluation.cd_stage_trend_figures import metric_value, curve_values, add_saved_metrics


def test_energy_ratio_uses_total_completions_not_unweighted_ratios():
    rows=[{"total_energy_j":10.,"completed":1,"energy_per_completed_task_j":10.},
          {"total_energy_j":10.,"completed":9,"energy_per_completed_task_j":10/9}]
    assert metric_value(rows,"energy_per_completed_task_j")==2.


def test_conditional_latency_weights_completions_and_skips_missing_zero_done():
    rows=[{"completed":90,"completed_task_delay_s":2.},
          {"completed":10,"completed_task_delay_s":4.},
          {"completed":0,"completed_task_delay_s":None}]
    assert metric_value(rows,"completed_task_delay_s")==2.2
    assert metric_value([rows[-1]],"completed_task_delay_s") is None


def test_no_transmissions_is_na_and_rate_pools_attempts():
    assert metric_value([{"outage_numerator":0,"outage_denominator":0}],"outage_pct") is None
    assert metric_value([{"outage_numerator":1,"outage_denominator":2},
                         {"outage_numerator":0,"outage_denominator":98}],"outage_pct")==1.


def test_curves_do_not_fill_missing_checkpoint_or_duplicate_seeds():
    rows=[{"method":"C","training_seed":s,"training_steps":step,"completion_pct":s}
          for s in (42,43,44) for step in range(4000,40001,4000)]
    assert curve_values({"rows":rows},"completion_pct","C")==[43.]*10
    with pytest.raises(ValueError,match="missing or duplicated"):
        curve_values({"rows":rows[:-1]},"completion_pct","C")
    with pytest.raises(ValueError,match="missing or duplicated"):
        curve_values({"rows":rows+[rows[0]]},"completion_pct","C")


def test_saved_reward_components_are_only_added_without_editing_old_values():
    row={"generated":10,"expired":3,"truncated":1,"outage_rate":None,"mean_episode_reward":3.5}
    raw=[{"metrics":{"completion_component":6.,"expiration_penalty":2.,
                     "workload_penalty":.4,"energy_penalty":.1}}]
    before=dict(row);result=add_saved_metrics(row,raw)
    assert row==before and all(result[k]==v for k,v in before.items())
    assert result["expiration_pct"]==30. and result["truncation_pct"]==10.
    assert result["outage_pct"] is None
    raw[0]["metrics"]["energy_penalty"]=.2
    with pytest.raises(ValueError,match="conserve"):
        add_saved_metrics(row,raw)
