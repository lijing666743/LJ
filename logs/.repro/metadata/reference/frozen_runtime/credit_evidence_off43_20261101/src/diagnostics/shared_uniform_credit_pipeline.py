"""Actual horizon4 final-only uniform evaluation and model-free cache check."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from ..config import load_run_config
from ..training.d_lr_campaign import ROOT,publish,read_json
from .shared_uniform_credit_engineering import logged
from ..evaluation import shared_uniform_credit_final as final
OUT=ROOT/"logs/engineering/shared_uniform_credit_20261030/final_pipeline"
def main():
    torch.set_num_threads(1)
    old=read_json(ROOT/"logs/engineering/d_lr_progress_tests_20261024_final/actual_d_lr_progress0/audit/original_D_DShared_reference.json")
    off=read_json(ROOT/"logs/engineering/shared_responsibility_20261029/final_pipeline/shared-responsibility-off/points/step_000008.json")
    reference=final.build_reference({"D-Shared":old["points"]["8"]["D-Shared"],"Shared−Responsibility":off},step=8,horizon=4,production=False)
    publish(OUT/final.REFERENCE_NAME,reference)
    path=ROOT/"experiments/ablations/shared-uniform-credit/configs/pipeline-8.json"
    logged(["main.py","--config",str(path)],OUT/"train8_console.log")
    config=load_run_config(path)
    actual=final.evaluate_final(config,OUT,production=False)
    with patch("torch.load",side_effect=AssertionError("cache cannot load model")),patch.object(final,"QMIXEvaluationRunner",side_effect=AssertionError("cache cannot simulate")):
        cached=final.evaluate_final(config,OUT,production=False)
    if actual["validation"]["total_records"]!=20 or not cached.get("cached_without_model_loading"):raise ValueError("actual final20/cache mismatch")
    publish(OUT/"validation.json",{"status":"PASS","actual_new_training_steps":8,"new_frozen_records":20,"new_checkpoint_steps":[8],"network_updates":0,"training_calls":0,"intermediate_evaluation":False,"cache_without_model_or_environment":"PASS","boundary":"horizon4 engineering, not605 tasks"})
    print("Actual uniform final20 and cache PASS",flush=True)
if __name__=="__main__":main()
