"""Check pooling and training-seed uncertainty without running a simulator."""
import math

import pytest

from src.evaluation.cd_stage_figures import pooled_metrics, seed_statistics


def row(generated, completed, energy, delay):
    return {"metrics":{"generated":generated,"completed":completed,
        "expired":generated-completed,"truncated":0,"total_energy_j":energy,
        "cpu_energy_j":energy,"tx_energy_j":0.,"total_reward":completed,
        "completed_task_e2e_delay_s":delay}}


def test_task_pooled_rate_differs_from_unweighted_scene_mean():
    m=pooled_metrics([row(100,10,20.,2.),row(10,10,5.,4.)])
    assert m["generated"]==110 and m["completed"]==20
    assert math.isclose(m["completion_pct"],100*20/110)
    assert m["completion_pct"]!=55.
    assert m["energy_per_completed_task_j"]==1.25
    assert m["completed_task_delay_s"]==3.


def test_completed_delay_weights_tasks_instead_of_scene_means():
    m=pooled_metrics([row(100,90,20.,2.),row(10,10,5.,4.)])
    assert m["completed_task_delay_s"]==2.2


def test_sample_sd_is_across_distinct_training_seeds():
    rows=[{"training_seed":s,"rate":v} for s,v in zip((42,43,44),(20.,30.,40.))]
    assert seed_statistics(rows,"rate")== (30.,10.)
    with pytest.raises(ValueError,match="distinct"):
        seed_statistics([rows[0],rows[0]],"rate")


def test_invalid_counts_and_energy_do_not_enter_figure_data():
    invalid=row(10,5,2.,1.)
    invalid["metrics"]["expired"]=6
    with pytest.raises(ValueError,match="task"):
        pooled_metrics([invalid])
    invalid=row(10,5,2.,1.);invalid["metrics"]["tx_energy_j"]=1.
    with pytest.raises(ValueError,match="energy"):
        pooled_metrics([invalid])


def test_no_completed_task_has_no_fake_ratio_or_delay():
    m=pooled_metrics([row(10,0,2.,None)])
    assert m["energy_per_completed_task_j"] is None and m["completed_task_delay_s"] is None


def test_outage_pools_actual_attempts_and_backlog_keeps_slot_start_mean():
    first,second=row(10,5,2.,1.),row(20,10,4.,2.)
    for record,backlog,attempts,outage in ((first,4.,2,1),(second,8.,98,0)):
        record["metrics"].update(backlog_mean_tasks=backlog,backlog_max_tasks=12,
            backlog_final_tasks=9,outage_numerator=outage,outage_denominator=attempts,
            executor_rejection=2,executor_downgrade=0)
    m=pooled_metrics([first,second])
    assert m["outage_rate"]==.01 and m["outage_rate"]!=.25
    assert m["backlog_mean_tasks"]==6. and m["last_slot_start_backlog_mean_tasks"]==9.
    assert m["executor_rejection"]==4
    for r in (first,second):r["metrics"].update(outage_numerator=0,outage_denominator=0)
    assert pooled_metrics([first,second])["outage_rate"] is None
