import random
import datetime

import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.callbacks import EarlyStopping

from initialise_NN_correction import *  
import functions_correction as fn
import norm_denorm as nd

## Settings
N_RUNS = 10
RUN_SEEDS = [SEED + i for i in range(N_RUNS)]      # e.g. 42 ... 51

out_folder = os.path.join("results_new", "robustness_correction_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
os.makedirs(out_folder, exist_ok=True)

## Metrics
def _metrics(exp, pred):
    mse = mean_squared_error(exp, pred)
    rmse = np.sqrt(mse)
    return {"r2": r2_score(exp, pred),
            "mse": mse,
            "rmse": rmse,
            "rrmse": 100 * rmse / np.mean(exp),
            "mape": mean_absolute_percentage_error(exp, pred) * 100}

METRICS = (["r2_sim", "r2_cor", "mse_sim", "mse_cor", "rmse_sim", "rmse_cor",
            "rrmse_sim", "rrmse_cor", "mape_sim", "mape_cor",
            "rrmse_reduction_%", "mape_reduction_%"])

## Train one model with a given seed / hyperparameter set, evaluate on test
def train_and_evaluate(hp, seed):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    fn.SEED = seed                     

    # New train/val split for every seed; normalisation recomputed from that train split
    X_tr, X_va, Y_tr, Y_va = train_test_split(X_data, Y_data, test_size=0.2, random_state=seed)
    norm = {"x_mean": np.mean(X_tr, axis=0), "x_std": np.std(X_tr, axis=0),
            "y_mean": np.mean(Y_tr, axis=0), "y_std": np.std(Y_tr, axis=0)}

    X_tr_n = nd.normalize(X_tr, norm["x_mean"], norm["x_std"])
    X_va_n = nd.normalize(X_va, norm["x_mean"], norm["x_std"])
    X_te_n = nd.normalize(X_test, norm["x_mean"], norm["x_std"])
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

    model = fn.build_model(hp, input_dim, output_dim)
    early_stopping = EarlyStopping(monitor='val_loss',
                                   patience=hp["patience"],
                                   restore_best_weights=True)
    model.fit(train_ds,
              validation_data=val_ds,
              epochs=hp["epochs"],
              callbacks=[early_stopping],
              shuffle=False, 
              verbose=0)

    # Test evaluation
    y_pred = np.array(nd.denorm(model.predict(X_te_n, verbose=0), norm["y_mean"], norm["y_std"]))
    corr = SIM_test + y_pred          

    rows = []
    for i, col in enumerate(sim_cols):
        s = _metrics(EXP_test[:, i], SIM_test[:, i])
        c = _metrics(EXP_test[:, i], corr[:, i])
        rows.append({
            "variable": col,
            "r2_sim": s["r2"], "r2_cor": c["r2"],
            "mse_sim": s["mse"], "mse_cor": c["mse"],
            "rmse_sim": s["rmse"], "rmse_cor": c["rmse"],
            "rrmse_sim": s["rrmse"], "rrmse_cor": c["rrmse"],
            "mape_sim": s["mape"], "mape_cor": c["mape"],
            "rrmse_reduction_%": 100 * (s["rrmse"] - c["rrmse"]) / s["rrmse"],
            "mape_reduction_%": 100 * (s["mape"] - c["mape"]) / s["mape"],
        })
    return rows

## Retrain with N_RUNS seeds
all_rows = []
for seed in RUN_SEEDS:
    print(f"\n=== Seed {seed} ===")
    for row in train_and_evaluate(hyperparameters, seed):
        all_rows.append({"seed": seed, **row})
    pd.DataFrame(all_rows).to_csv(os.path.join(out_folder, "seeds_test_results.csv"), index=False) 
seed_df = pd.DataFrame(all_rows)
summary = seed_df.groupby("variable", sort=False)[METRICS].agg(["mean", "std"])
summary.to_csv(os.path.join(out_folder, "seeds_test_summary.csv"))
print(f"\n=== Mean / std over {N_RUNS} seeds (test set) ===")
print(summary.to_string())

print("\nResults saved in:", out_folder)