# File to initialise the needed parameters for the NN part of the hybrid model

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import os
import datetime

import norm_denorm as nd

## ----------------------------------------------------------------
## Paths
## ----------------------------------------------------------------
## Data paths
train_path = "train_data.csv"
test_path = "test_data.csv"

## Save path
save_folder = "saved_models_new"
name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
save_path = os.path.join(save_folder, name)

## Load path
version = " "

load_path = os.path.join(save_folder, version)

## Results path
results_path = os.path.join("results_new", version) 

## Evaluation results
results_file = os.path.join("results_new", "all_results.csv")
CSV_FILE = os.path.join("results_new", "optuna_trials_gen.csv")
results_folder = "results_new"

## ----------------------------------------------------------------
## Hyperparameters
## ----------------------------------------------------------------
hyperparameters = {
    "layers": [128], 
    "activation": 'relu',
    "dropout_rate": 0.1, 
    "l2": 1e-4,
    "learning_rate": 1e-4,
    "batch_size": 32,
    "patience": 20,
    "epochs": 500
}

# Seed
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

## ----------------------------------------------------------------
## Import data
## ----------------------------------------------------------------
X_cols = ['comp_freq_sim', 
          'T_w_in_sim', 'T_b_in_sim', 'T_w_out_sim',  
          'T_con_in_sim', 'T_con_out_sim', 'T_evap_out_sim',  
          "ref_mass_flow_sim", "p_high_sim", "p_low_sim", "P_elec_sim"]
Y_cols = ["ref_mass_flow_residual", "p_high_residual", "p_low_residual"]
sim_cols = ["ref_mass_flow_sim", "p_high_sim", "p_low_sim"]
exp_cols = ["ref_mass_flow_exp", "p_high_exp", "p_low_exp"]

# Train data
train_data, header_map = nd.load_csv_with_header_map(train_path)
test_data, _           = nd.load_csv_with_header_map(test_path)

# Train data
X_data, X_map = nd.get_cols(train_data, X_cols, header_map)
Y_data, Y_map = nd.get_cols(train_data, Y_cols, header_map)
SIM_data, _ = nd.get_cols(train_data, sim_cols, header_map)
EXP_data, _ = nd.get_cols(train_data, exp_cols, header_map)

X_train, X_val, \
Y_train, Y_val, \
SIM_train, SIM_val, \
EXP_train, EXP_val = train_test_split(
    X_data,
    Y_data,
    SIM_data,
    EXP_data,
    test_size=0.2,
    random_state=42
)

input_dim = len(X_cols)
output_dim = len(Y_cols)

# Test data
X_test, _ = nd.get_cols(test_data, X_cols, header_map)
Y_test, _ = nd.get_cols(test_data, Y_cols, header_map)
SIM_test, _ = nd.get_cols(test_data, sim_cols, header_map)
EXP_test, _ = nd.get_cols(test_data, exp_cols, header_map)

## ----------------------------------------------------------------
## Normalisation
## ----------------------------------------------------------------
normalization = {
    "x_mean": np.mean(X_train, axis=0),
    "x_std": np.std(X_train, axis=0),
    "y_mean": np.mean(Y_train, axis=0),
    "y_std": np.std(Y_train, axis=0)
}

# Normalise data
X_train_norm = nd.normalize(X_train, normalization["x_mean"], normalization["x_std"])
X_val_norm = nd.normalize(X_val, normalization["x_mean"], normalization["x_std"])
X_test_norm = nd.normalize(X_test, normalization["x_mean"], normalization["x_std"])
Y_train_norm = nd.normalize(Y_train, normalization["y_mean"], normalization['y_std'])
Y_val_norm = nd.normalize(Y_val, normalization["y_mean"], normalization["y_std"])
Y_test_norm = nd.normalize(Y_test, normalization["y_mean"], normalization["y_std"])

# Create datasets
train_dataset = (
    tf.data.Dataset.from_tensor_slices((X_train_norm, Y_train_norm))
    .shuffle(buffer_size=len(X_train), seed=SEED)
    .batch(hyperparameters["batch_size"], drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

val_dataset = (
    tf.data.Dataset.from_tensor_slices((X_val_norm, Y_val_norm))
    .batch(hyperparameters["batch_size"], drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)