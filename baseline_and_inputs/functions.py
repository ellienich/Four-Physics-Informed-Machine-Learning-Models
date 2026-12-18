import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping
from keras import layers, regularizers
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
import csv
import random

from initialise_NN import *
import norm_denorm as nd

def build_model(hyperparameters, input_dim, output_dim):
    model = keras.Sequential()

    model.add(layers.Input(shape=(input_dim,)))

    for units in hyperparameters["layers"]:
        model.add(layers.Dense(units, 
                               activation=hyperparameters["activation"], 
                               kernel_regularizer=regularizers.l2(hyperparameters["l2"]),
                               kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=SEED)))
        model.add(layers.Dropout(hyperparameters["dropout_rate"], seed=SEED))

    model.add(layers.Dense(output_dim, 
                           activation='linear', 
                           kernel_regularizer=regularizers.l2(hyperparameters["l2"]),
                           kernel_initializer=tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=SEED)))

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=hyperparameters["learning_rate"]),
                  loss=keras.losses.MeanSquaredError(), metrics=["accuracy"])
    
    return model

def evaluate_model(model, X_test_norm, y_test_norm, version, type, save_predictions=False):
    # Predict
    y_pred_norm = model.predict(X_test_norm)

    # Denormalise
    y_pred = np.array(nd.denorm(y_pred_norm, normalization["y_mean"], normalization["y_std"]))
    y_test = np.array(nd.denorm(y_test_norm, normalization["y_mean"], normalization["y_std"]))

    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
    if y_test.ndim == 1:
        y_test = y_test.reshape(-1, 1)

    n_outputs = y_test.shape[1]

    # -------------------------------------------------
    # Save denormalised predictions
    # -------------------------------------------------
    if save_predictions:
        pred_df = pd.DataFrame()

        for i in range(n_outputs):
            pred_df[f"{Y_cols[i]}_true"] = y_test[:, i]
            pred_df[f"{Y_cols[i]}_pred"] = y_pred[:, i]
            pred_df[f"{Y_cols[i]}_error"] = y_pred[:, i] - y_test[:, i]

        path_name = os.path.join(predictions_path, f"input_gen_{type}_predictions.csv")
        pred_df.to_csv(path_name,
            index=False
        )

        print(f"Saved predictions to {path_name}")

    # Calculate metrics
    metrics = []
    for i in range(n_outputs):
        y_true = y_test[:, i]
        y_p = y_pred[:, i]

        r2 = r2_score(y_true, y_p)
        mse = mean_squared_error(y_true, y_p)
        rmse = np.sqrt(mse)
        mape = mean_absolute_percentage_error(y_true, y_p) * 100

        metrics.append({
            'variable': Y_cols[i],
            'r2': r2,
            'mse': mse,
            'rmse': rmse,
            'rrmse': rmse / np.mean(y_true) * 100,
            'mape': mape
        })

    # Save to CSV
    metrics_df = pd.DataFrame(metrics)
    metrics_df = pd.concat([
        pd.DataFrame({"variable": [version +" "+ type], 'r2': [''], 'mse': [''], 'rmse': [''], 'rrmse': [''], 'mape': ['']}), 
        metrics_df
    ], ignore_index=True)
    metrics_df.to_csv(results_file, mode='a', header=False, index=False)
    print(metrics_df)

    # Plots
    plt.figure(figsize=(12, 5 * n_outputs))
    for i in range(n_outputs):
        plt.subplot(y_test.shape[1], 1, i+1)
        plt.scatter(y_test[:, i], y_pred[:, i], alpha=0.5)
        plt.plot([min(y_test[:, i]), max(y_test[:, i])],
                [min(y_test[:, i]), max(y_test[:, i])], 'r--')
        plt.xlabel('True')
        plt.ylabel('Predicted')
        plt.title(Y_cols[i])
    plt.tight_layout()
    if SAVE_PLOTS == True:
        plt.savefig(os.path.join(results_path, f"{type}_true_vs_pred.png"))
    plt.show()

    plt.figure(figsize=(5, 5 * n_outputs))
    for i in range(n_outputs):
        residuals = 100* (y_test[:, i] - y_pred[:, i]) / y_test[:, i]
        plt.subplot(y_test.shape[1], 1, i+1)
        plt.hist(residuals, bins=20, alpha=0.7)
        plt.xlabel('Residuals (%)')
        plt.ylabel('Frequency')
        plt.title(Y_cols[i])
    plt.tight_layout()
    if SAVE_PLOTS == True:
        plt.savefig(os.path.join(results_path, f"{type}_residuals.png"))
    plt.show()