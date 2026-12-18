import random

import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.callbacks import EarlyStopping

from initialise_NN import *
import functions as fn
import norm_denorm as nd

## Settings
N_RUNS = 10
RUN_SEEDS = [SEED + i for i in range(N_RUNS)]      

out_folder = os.path.join("results_new", f"robustness_{name}")
os.makedirs(out_folder, exist_ok=True)

## Train one model with a given seed / hyperparameter set, evaluate on test
def train_and_evaluate(hp, seed):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    fn.SEED = seed                      
    tf.keras.backend.clear_session()

    # New train/val split for every seed; normalisation recomputed from that train split
    X_tr, X_va, Y_tr, Y_va = train_test_split(X_data, Y_data, test_size=0.2, random_state=seed)
    norm = {
        "x_mean": np.mean(X_tr, axis=0), "x_std": np.std(X_tr, axis=0),
        "y_mean": np.mean(Y_tr, axis=0), "y_std": np.std(Y_tr, axis=0),
    }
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
              verbose=0)

    # Test evaluation
    y_pred = np.array(nd.denorm(model.predict(X_te_n, verbose=0), norm["y_mean"], norm["y_std"]))
    y_true = np.array(Y_test)

    rows = []
    for i, col in enumerate(Y_cols):
        mse = mean_squared_error(y_true[:, i], y_pred[:, i])
        rmse = np.sqrt(mse)
        rows.append({
            "variable": col,
            "r2": r2_score(y_true[:, i], y_pred[:, i]),
            "mse": mse,
            "rmse": rmse,
            "rrmse": rmse / np.mean(y_true[:, i]) * 100,
            "mape": mean_absolute_percentage_error(y_true[:, i], y_pred[:, i]) * 100,
        })
    return rows


METRICS = ["r2", "mse", "rmse", "rrmse", "mape"]

## Retrain with 10 seeds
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