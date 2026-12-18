import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from keras import layers, regularizers
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
import csv
import random

from initialise_NN_correction import *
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
                  loss=keras.losses.MeanSquaredError(), metrics=["mse"])
    
    return model

def evaluate_model(model, X_test_norm, y_test_norm, sim_test, exp_test, version, type, save_predictions=False):
    # Predict
    y_pred_norm = model.predict(X_test_norm)

    # Denormalise
    y_pred = np.array(nd.denorm(y_pred_norm, normalization["y_mean"], normalization["y_std"]))
    y_test = np.array(nd.denorm(y_test_norm, normalization["y_mean"], normalization["y_std"]))

    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
    if y_test.ndim == 1:
        y_test = y_test.reshape(-1, 1)

    corr = sim_test + y_pred
    n_outputs = y_test.shape[1]

    # Save denormalised predictions
    if save_predictions:
        pred_df = pd.DataFrame()

        for i in range(n_outputs):
            pred_df[f"{Y_cols[i]}_true"] = y_test[:, i]
            pred_df[f"{Y_cols[i]}_pred"] = y_pred[:, i]
            pred_df[f"{Y_cols[i]}_error"] = y_pred[:, i] - y_test[:, i]

        pred_df.to_csv(
            os.path.join(results_folder, f"hybrid_gen_{type}_predictions.csv"),
            index=False
        )

        print(f"Saved predictions to {os.path.join(results_folder, f"hybrid_gen_{type}_predictions.csv")}")

    # Calculate metrics
    metrics = []
    for i in range(n_outputs):
        exp_i = exp_test[:, i]
        sim_i = sim_test[:, i]
        corr_i = corr[:, i]

        r2_sim = r2_score(exp_i, sim_i)
        mse_sim = mean_squared_error(exp_i, sim_i)
        rmse_sim = np.sqrt(mse_sim)
        rrmse_sim = 100 * rmse_sim / np.mean(exp_i)
        mape_sim = mean_absolute_percentage_error(exp_i, sim_i) * 100

        r2_corr = r2_score(exp_i, corr_i)
        mse_corr = mean_squared_error(exp_i, corr_i)
        rmse_corr = np.sqrt(mse_corr)
        rrmse_corr = 100 * rmse_corr / np.mean(exp_i)
        mape_corr = mean_absolute_percentage_error(exp_i, corr_i) * 100

        metrics.append({
            "variable": sim_cols[i],

            "r2_sim": r2_sim,
            "r2_cor": r2_corr,

            "mse_sim": mse_sim,
            "mse_cor": mse_corr,

            "rmse_sim": rmse_sim,
            "rmse_cor": rmse_corr,

            "rrmse_sim": rrmse_sim,
            "rrmse_cor": rrmse_corr,

            "mape_sim": mape_sim,
            "mape_cor": mape_corr,

            "rrmse_reduction_%":
                100*(rrmse_sim-rrmse_corr)/rrmse_sim,
            "mape_reduction_%": 100*(mape_sim - mape_corr) / mape_sim
            })

    # Save to CSV
    metrics_df = pd.DataFrame(metrics)
    metrics_df = pd.concat([
        pd.DataFrame({"variable": [version +" "+ type]}), 
        metrics_df
    ], ignore_index=True)
    metrics_df.to_csv(results_file, mode='a', header=False, index=False)
    print(metrics_df)

    # Plots
    plt.figure(figsize=(12, 5 * n_outputs))
    for i in range(n_outputs):
        plt.subplot(n_outputs, 1, i+1)
        plt.scatter(exp_test[:,i],sim_test[:,i],alpha=0.6,label="Simulation")
        plt.scatter(exp_test[:,i],corr[:,i],alpha=0.6,label="Corrected")
        lims = [exp_test[:,i].min(),exp_test[:,i].max()]
        plt.plot(lims,lims,'k--')
        plt.xlabel("Experiment")
        plt.ylabel("Prediction")
        plt.title(sim_cols[i])
        plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_path, f"{type}_true_vs_pred.png"))
    plt.show()

    plt.figure(figsize=(5, 5 * n_outputs))
    for i in range(n_outputs):
        sim_error = 100 * (exp_test[:, i] - sim_test[:, i]) / exp_test[:, i]
        corr_error = 100 * (exp_test[:, i] - corr[:, i]) / exp_test[:, i]
        plt.subplot(n_outputs, 1, i + 1)
        plt.hist(sim_error,bins=20,alpha=0.5,label="Simulation")
        plt.hist(corr_error,bins=20,alpha=0.5,label="Corrected")
        plt.xlabel("Prediction error (%)")
        plt.ylabel("Frequency")
        plt.title(sim_cols[i])
        plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_path, f"{type}_residuals.png"))
    plt.show()