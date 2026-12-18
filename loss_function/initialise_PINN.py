import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import os

from PINN_compressor_loss_function import compressor_PINN
import norm_denorm as nd

## ----------------------------------------------------------------
## Flags
## ----------------------------------------------------------------
PHYSICS = True
LR = False
GRADNORM = False
SIMPLE = False
save_model = True

## ----------------------------------------------------------------
## Paths
## ----------------------------------------------------------------
## Data paths
train_path = "train_data.csv"
test_path = "test_data.csv"

## Save path
save_path = "saved_models_new"
os.makedirs(save_path, exist_ok=True)

## Load path
version = " " 
load_path = os.path.join(save_path, version)

## Results path
results_path = os.path.join("results_new", version)
os.makedirs(results_path, exist_ok=True) 

## Evaluation results
results_file = "results_new/all_results.csv"
CSV_FILE = "results_new/optuna_PINN_new.csv"
predictions_path = os.path.join(results_path, "predictions")
os.makedirs(predictions_path, exist_ok=True) 

## ----------------------------------------------------------------
## Global settings
## ----------------------------------------------------------------
# Seed
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

## ----------------------------------------------------------------
## Data indexes
## ----------------------------------------------------------------
X_cols = ['comp_freq', 'T_w_in', 'T_b_in', 'T_w_out', 'T_con_in', 'T_con_out', 'T_evap_out']
Y_cols = ['ref_mass_flow', 'p_high', 'p_low', 'vol_eff_calc']
physics_pairs = [["ref_mass_flow", "physics_mdot"]]

input_dim = len(X_cols)
## ----------------------------------------------------------------
## Import data
## ----------------------------------------------------------------
train_data, header_map = nd.load_csv_with_header_map(train_path)
test_data, _           = nd.load_csv_with_header_map(test_path)

# Train data
X_data, X_map = nd.get_cols(train_data, X_cols, header_map)
Y_data, Y_map = nd.get_cols(train_data, Y_cols, header_map)

X_train, X_val, Y_train, Y_val = train_test_split(X_data, Y_data, test_size=0.2, random_state=SEED)

# Test data
test_data, test_map = nd.load_csv_with_header_map(test_path)

X_test, _ = nd.get_cols(test_data, X_cols, test_map)
Y_test, _ = nd.get_cols(test_data, Y_cols, test_map)
## ----------------------------------------------------------------
## Hyperparameters
## ----------------------------------------------------------------
indices = X_map | Y_map

hyperparameters = {
    "data_indices": indices,
    "input_dim": input_dim,
    "nn_names": Y_cols,
    "physics_pairs": physics_pairs,
    "NN_layers": [256],
    "Physics_layers": [0],
    "tolerance": 0.05,
    "n_collocation": 1000,
    "activation": "tanh",
    "dropout_rate": 0.1, 
    "l2": 1e-4,
    "learning_rate": 1e-49, 
    "physics_weight": 22, 
    "batch_size": 32,
    "epochs" : 1000,
    "loss": tf.keras.losses.MeanSquaredError(),
    "initializer": tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=SEED),
    "early_stopping": True,
    "patience": 20,
    "min_delta": 1e-6,
    "SEED": SEED,
    "gradnorm_alpha": 1.5,
    "gradnorm_ema": 0.9,
    "lr_min": 1e-5,
    "warmup_epochs": 20
}

## ----------------------------------------------------------------
## Normalisation
## ----------------------------------------------------------------
normalization = {
    "x_mean": np.mean(X_train, axis=0),
    "x_std": np.std(X_train, axis=0),
    "y_mean": np.mean(Y_train, axis=0),
    "y_std": np.std(Y_train, axis=0), 
    "x_min": np.min(X_train, axis=0),
    "x_max" : np.max(X_train, axis=0)
}

# Normalise data
X_train_norm = nd.normalize(X_train, normalization["x_mean"], normalization["x_std"])
X_val_norm = nd.normalize(X_val, normalization["x_mean"], normalization["x_std"])
X_test_norm = nd.normalize(X_test, normalization["x_mean"], normalization["x_std"])
Y_train_norm = nd.normalize(Y_train, normalization["y_mean"], normalization['y_std'])
Y_val_norm = nd.normalize(Y_val, normalization["y_mean"], normalization["y_std"])
Y_test_norm = nd.normalize(Y_test, normalization["y_mean"], normalization["y_std"])

X_Train_Norm = nd.normalize(X_train, normalization["x_mean"], normalization["x_std"])
Y_Train_Norm = nd.normalize(Y_train, normalization["y_mean"], normalization["y_std"])