import os
import random
import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from initialise_PINN import * 
import norm_denorm as nd


## Settings
N_RUNS = 10
RUN_SEEDS = [SEED + i for i in range(N_RUNS)]      

out_folder = os.path.join("results_new", "robustness_PINN_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
os.makedirs(out_folder, exist_ok=True)

METRICS = ["MSE", "RMSE", "RRMSE", "R2", "MAPE"]    

## Rebuild the raw train pool (train + val) and raw test set
def to_raw(arr_norm, mean, std):
    return np.asarray(arr_norm) * np.asarray(std) + np.asarray(mean)

X_pool = np.concatenate([to_raw(X_train_norm, normalization["x_mean"], normalization["x_std"]),
                         to_raw(X_val_norm,   normalization["x_mean"], normalization["x_std"])])
Y_pool = np.concatenate([to_raw(Y_train_norm, normalization["y_mean"], normalization["y_std"]),
                         to_raw(Y_val_norm,   normalization["y_mean"], normalization["y_std"])])
X_test_raw = to_raw(X_test_norm, normalization["x_mean"], normalization["x_std"])
Y_test_raw = to_raw(Y_test_norm, normalization["y_mean"], normalization["y_std"])

## Train one model with a given seed / hyperparameter set, evaluate on test
def train_and_evaluate(hp, seed):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)

    # New train/val split for every seed; normalisation recomputed from that train split
    X_tr, X_va, Y_tr, Y_va = train_test_split(X_pool, Y_pool, test_size=0.2, random_state=seed)
    norm = {**normalization,
            "x_mean": np.mean(X_tr, axis=0), "x_std": np.std(X_tr, axis=0),
            "y_mean": np.mean(Y_tr, axis=0), "y_std": np.std(Y_tr, axis=0),
            "x_min":  np.min(X_tr, axis=0),  "x_max": np.max(X_tr, axis=0)}

    X_tr_n = nd.normalize(X_tr, norm["x_mean"], norm["x_std"])
    X_va_n = nd.normalize(X_va, norm["x_mean"], norm["x_std"])
    X_te_n = nd.normalize(X_test_raw, norm["x_mean"], norm["x_std"])
    Y_tr_n = nd.normalize(Y_tr, norm["y_mean"], norm["y_std"])
    Y_va_n = nd.normalize(Y_va, norm["y_mean"], norm["y_std"])

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_tr_n, Y_tr_n))
        .shuffle(buffer_size=len(X_tr), seed=seed)
        .batch(hp["batch_size"], drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_va_n, Y_va_n))
        .batch(hp["batch_size"], drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Seed-dependent initialiser and dropout seed
    hp_run = {**hp,
              "SEED": seed,
              "initializer": tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=seed)}

    comp_model = compressor_PINN(hyperparameters=hp_run,
                                 normalization=norm,
                                 physics=PHYSICS, ad_lr=LR,
                                 gradnorm=GRADNORM,
                                 save_path=None)
    comp_model.fit(train_ds, val_ds)

    # Test evaluation
    Y_pred_norm = comp_model.model(np.asarray(X_te_n, dtype=np.float32))
    pred_NN = {}
    for n in comp_model.nn_names:
        idx = comp_model.data_indices[n]
        pred_NN[n] = nd.denorm(Y_pred_norm[n], comp_model.y_mean[idx], comp_model.y_std[idx])
    Y_pred_arr = comp_model.pred_dict_to_array(pred_NN, comp_model.nn_names)

    results = comp_model.evaluate_model(Y_pred_arr, Y_test_raw, var_names=comp_model.nn_names)
    return results.rename_axis("variable").reset_index()    

## Retrain with N_RUNS seeds
seed_frames = []
for seed in RUN_SEEDS:
    print(f"\n=== Seed {seed} ===")
    res = train_and_evaluate(hyperparameters, seed)
    seed_frames.append(res.assign(seed=seed))
    pd.concat(seed_frames).to_csv(os.path.join(out_folder, "seeds_test_results.csv"), index=False)

seed_df = pd.concat(seed_frames, ignore_index=True)
summary = seed_df.groupby("variable", sort=False)[METRICS].agg(["mean", "std"])
summary.to_csv(os.path.join(out_folder, "seeds_test_summary.csv"))
print(f"\n=== Mean / std over {N_RUNS} seeds (test set) ===")
print(summary.to_string())

print("\nResults saved in:", out_folder)