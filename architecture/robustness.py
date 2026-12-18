import os
import json
import datetime

import pandas as pd
import tensorflow as tf

from hp_utils import train_one_run, test_results_df, params_to_overrides, BEST_PARAMS_FILE

import config_newer as config

## Use optuna baseline file
if os.path.isfile(BEST_PARAMS_FILE):
    with open(BEST_PARAMS_FILE) as f:
        BASE = params_to_overrides(json.load(f))
    print("Baseline = Optuna best params from", BEST_PARAMS_FILE)
else:
    BASE = {}
    print("No Optuna result found, baseline = config_new.py")

## Settings
N_RUNS = 10
RUN_SEEDS = [config.SEED + i for i in range(N_RUNS)]      

out_folder = os.path.join("results_new", "robustness" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
os.makedirs(out_folder, exist_ok=True)

METRICS = ["mse", "rmse", "rrmse", "r2", "mape"]    

## Train one model with a given seed / overrides, evaluate on test
def train_and_evaluate(overrides, seed):
    # The seed drives init, dropout, shuffling AND the train/val split;
    # normalisation is recomputed from that train split inside initialise().
    model, ctx, _ = train_one_run(overrides, seed)
    res = test_results_df(model, ctx)
    tf.keras.backend.clear_session()
    return res.reset_index()    # columns: variable + metrics, one row per target

## Retrain with N_RUNS seeds
seed_frames = []
for seed in RUN_SEEDS:
    print(f"\n=== Seed {seed} ===")
    res = train_and_evaluate(BASE, seed)
    seed_frames.append(res.assign(seed=seed))
    pd.concat(seed_frames).to_csv(os.path.join(out_folder, "seeds_test_results.csv"), index=False)

seed_df = pd.concat(seed_frames, ignore_index=True)
summary = seed_df.groupby("variable", sort=False)[METRICS].agg(["mean", "std"])
summary.to_csv(os.path.join(out_folder, "seeds_test_summary.csv"))
print(f"\n=== Mean / std over {N_RUNS} seeds (test set) ===")
print(summary.to_string())

print("\nResults saved in:", out_folder)