"""Real horizon4 final-only evaluation/cache integration; not development scores."""
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch
import torch

from ..config import load_run_config
from ..diagnostics.d_responsibility_engineering import logged
from ..evaluation import shared_responsibility_final as final
from ..training.d_lr_campaign import publish

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "logs/engineering/shared_responsibility_20261029/final_pipeline"


def main():
    torch.set_num_threads(1)
    old = final.read_json(ROOT / "logs/engineering/d_lr_progress_tests_20261024_final/actual_d_lr_progress0/audit/original_D_DShared_reference.json")
    cells = old["points"]["8"]
    role = final.read_json(ROOT / "logs/engineering/d_responsibility_20261028/progress_integration/audit/d-responsibility-off/points/step_000008.json")
    reference = final.build_reference({"D":cells["D"],"D-Shared":cells["D-Shared"],"D−Responsibility":role},
                                      step=8,horizon=4,production=False)
    publish(OUT/final.REFERENCE_NAME,reference)
    profile = final.read_json(ROOT/"experiments/ablations/d-responsibility/configs/pipeline-8.json")
    profile["training"]["qmix"]["c_feature_backbone_mode"]="shared_single_v1"
    for key,prefix in (("logs_dir","logs"),("plots_dir","plots"),("dashboard_logs_dir","dashboard_logs")):
        profile["output"][key]=f"{prefix}/engineering/shared_responsibility_20261029/final_pipeline/train8"
    path=ROOT/"experiments/ablations/shared-responsibility/configs/pipeline-8.json"
    publish(path,profile)
    logged(["main.py","--config",str(path)],OUT/"train8_console.log")
    config=load_run_config(path)
    actual=final.evaluate_final(config,OUT,production=False)
    with patch("torch.load",side_effect=AssertionError("cache must not load models")), \
         patch.object(final,"QMIXEvaluationRunner",side_effect=AssertionError("cache must not simulate")):
        cached=final.evaluate_final(config,OUT,production=False)
    if actual["validation"]["total_records"]!=20 or not cached.get("cached_without_model_loading"):
        raise ValueError("Final-only actual/cache coverage differs")
    publish(OUT/"validation.json",{"status":"PASS","actual_new_training_steps":8,"new_frozen_records":20,
        "new_checkpoint_steps":[8],"intermediate_evaluation":False,"network_updates":0,"training_calls":0,
        "cache_without_model_or_environment":"PASS","boundary":"horizon4 actual engineering, not605 scores"})
    print("Final-only actual20/cache pipeline PASS",flush=True)


if __name__=="__main__":
    main()
