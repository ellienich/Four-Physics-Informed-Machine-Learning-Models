import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from initialise_newer import initialise
import config_newer as config


# ------------------------------------------------------------
# Denormalize predictions
# ------------------------------------------------------------

def denormalize_predictions(predictions, normalization):

    y_mean = normalization["y_mean"]
    y_std = normalization["y_std"]

    output_index = {
        key: i
        for i, key in enumerate(config.OUTPUT_KEYS)
    }

    outputs = {}

    for key, value in predictions.items():

        idx = output_index[key]

        outputs[key] = (
            value * y_std[idx]
            + y_mean[idx]
        )
    
    if "P_low" in outputs:
        outputs["P_high"] = outputs["P_low"] + outputs["P_diff"]

    return outputs


# ------------------------------------------------------------
# Predict entire dataset
# ------------------------------------------------------------

def predict_dataset(model, X, Y):

    predictions = model(X, training=False)

    predictions = {
        key: value.numpy()
        for key, value in predictions.items()
    }

    targets = {
        key: np.asarray(Y[key])
        for key in predictions
    }

    return predictions, targets


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

def evaluate(predictions, targets):
    results = {}

    for key in predictions:
        mse = np.mean((predictions[key] - targets[key])**2)
        rmse = np.sqrt(mse)
        rrmse = rmse / np.mean(np.abs(targets[key])) * 100
        mape = np.mean(np.abs((targets[key] - predictions[key]) / targets[key])) * 100
        r2 = 1.0 - (np.sum((predictions[key] - targets[key])**2) / np.sum((targets[key] - np.mean(targets[key]))**2))

        results[key] = {
            "r2": r2,
            "mse": mse,
            "rmse": rmse,
            "rrmse": rrmse,
            "mape": mape
        }

    return results

# ------------------------------------------------------------
# Save Results
# ------------------------------------------------------------
def results_to_df(results):
    df = pd.DataFrame(results).T
    df = df[["r2", "mse", "rmse", "rrmse", "mape"]]
    df.index.name = "variable"
    return df

def save_results(csv_path, version, type, results_df):
    if os.path.exists(csv_path):
        with open(csv_path, 'r') as f:
            existing_content = f.read()
    else:
        existing_content = ""

    with open(csv_path, 'a' if existing_content else 'w') as f:
        if existing_content and not existing_content.endswith('\n\n'):
            if existing_content.endswith('\n'):
                f.write('\n')
            else:
                f.write('\n\n')

        f.write(f"{version} {type}\n")
        headers = ','.join(results_df.columns)
        f.write(f", {headers}\n")
        results_df.to_csv(f, header=False, index=True)

    print(f"{type} results saved to {csv_path} with name {version}")

# ------------------------------------------------------------
# Plot training / validation loss
# ------------------------------------------------------------

def plot_loss(history, result_path=None):
    """
    Plots training and validation total loss curves.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 6))
    plt.plot(epochs, history["train_loss"], label='Training Loss', color='g')
    plt.plot(epochs, history["val_loss"], label='Validation Loss', color=(0.80, 0.40, 0.0))
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Total Loss over Epochs')
    plt.legend()
    plt.tight_layout()

    if result_path is not None:
        spath = os.path.join(result_path, "loss_plot.png")
        plt.savefig(spath)

    plt.show()


# ------------------------------------------------------------
# True vs predicted 
# ------------------------------------------------------------

def plot_prediction(predictions, targets, result_path=None, type=None,
                     ymin_zero=False, sort_by=False):
    """
    Plots true vs predicted values for each output key.
    Assumes predictions/targets are dicts of (N, 1) arrays, already denormalised.
    """

    for key in predictions:
        true_vals = targets[key][:, 0]
        pred_vals = predictions[key][:, 0]

        if sort_by:
            sort_idx = np.argsort(true_vals)
            true_plot = true_vals[sort_idx]
            pred_plot = pred_vals[sort_idx]
        else:
            true_plot = true_vals
            pred_plot = pred_vals

        x_axis = range(len(true_plot))

        plt.figure(figsize=(8, 4))

        plt.plot(x_axis, true_plot, color=(0.0, 0.45, 0.70), label="True")
        plt.plot(x_axis, pred_plot, color=(0.8, 0.475, 0.655), label="NN Prediction")

        x_label = f"Sample (sorted by {key})" if sort_by else "Time"
        plt.xlabel(x_label)
        plt.ylabel("Value")
        plt.title(key)
        plt.legend()
        if ymin_zero:
            plt.ylim(bottom=0)
        plt.tight_layout()

        if result_path is not None:
            fname = f"{key.lower()}_{type}_prediction.png"
            spath = os.path.join(result_path, fname)
            plt.savefig(spath)

        plt.show()


# ------------------------------------------------------------
# True vs predicted
# ------------------------------------------------------------

def plot_fit(predictions, targets, result_path=None, type=None):
    """
    Scatter plot of true vs predicted values for each output key.
    Assumes predictions/targets are dicts of (N, 1) arrays, already denormalised.
    """

    for key in predictions:
        true_vals = targets[key][:, 0]
        pred_vals = predictions[key][:, 0]

        plt.figure(figsize=(8, 4))

        plt.scatter(true_vals, pred_vals, color=(0.8, 0.475, 0.655), label="NN")
        plt.plot(true_vals, true_vals, color=(0.0, 0.45, 0.70), linestyle='--')

        plt.xlabel("True Values")
        plt.ylabel("Predicted Values")
        plt.title(key)
        plt.legend()
        plt.tight_layout()

        if result_path is not None:
            fname = f"{key.lower()}_{type}_fit.png"
            spath = os.path.join(result_path, fname)
            plt.savefig(spath)

        plt.show()


# ------------------------------------------------------------
# Residual histograms
# ------------------------------------------------------------

def plot_residuals(predictions, targets, percentage=True,
                    result_path=None, type=None):
    """
    Histogram of residuals (or percentage error) for each output key.
    Assumes predictions/targets are dicts of (N, 1) arrays, already denormalised.
    """

    for key in predictions:
        true_vals = targets[key][:, 0]
        pred_vals = predictions[key][:, 0]

        residuals = true_vals - pred_vals

        plt.figure(figsize=(4, 4))

        if percentage:
            nn_error = (residuals / true_vals) * 100
            plt.hist(nn_error, bins=30, alpha=0.5,
                      color=(0.835, 0.369, 0.0), edgecolor='black', label="NN")
            plt.xlabel("Percentage Error (%)")
        else:
            plt.hist(residuals, bins=30,
                      color=(0.835, 0.369, 0.0), edgecolor='black')
            plt.xlabel("Error")

        plt.ylabel("Frequency")
        plt.title(key)
        plt.legend()
        plt.tight_layout()

        if result_path is not None:
            fname = f"{key.lower()}_{type}_res.png"
            spath = os.path.join(result_path, fname)
            plt.savefig(spath)

        plt.show()


# ------------------------------------------------------------
# Residuals vs true value
# ------------------------------------------------------------

def plot_residuals_vs_true(predictions, targets, percentage=True,
                            result_path=None, type=None):
    """
    Plots residuals (or percentage error) against true values for each output key.
    Assumes predictions/targets are dicts of (N, 1) arrays, already denormalised.
    """

    for key in predictions:
        true_vals = targets[key][:, 0]
        pred_vals = predictions[key][:, 0]

        residuals = true_vals - pred_vals
        nn_error = (residuals / true_vals) * 100 if percentage else residuals

        sort_idx = np.argsort(true_vals)

        plt.figure(figsize=(6, 4))

        plt.plot(true_vals[sort_idx], nn_error[sort_idx],
                 color=(0.835, 0.369, 0.0), alpha=0.8, label="NN")

        plt.axhline(0, color=(0.0, 0.45, 0.70), linestyle='--', linewidth=1)
        plt.xlabel("True Value")
        plt.ylabel("Percentage Error (%)" if percentage else "Residual")
        plt.title(key)
        plt.legend()
        plt.tight_layout()

        if result_path is not None:
            fname = f"{key.lower()}_{type}_res_vs_true.png"
            spath = os.path.join(result_path, fname)
            plt.savefig(spath)

        plt.show()

# ------------------------------------------------------------
# Save Predictions
# ------------------------------------------------------------

def save_predictions(csv_path, predictions, targets):
    """
    Save denormalised predictions and true values to a CSV.

    Parameters
    ----------
    csv_path : str
        Output csv file.
    predictions : dict
        Dictionary of denormalised predictions.
    targets : dict
        Dictionary of denormalised true values.
    """

    df = pd.DataFrame()

    for key in targets:
        true = np.asarray(targets[key]).reshape(-1)
        pred = np.asarray(predictions[key]).reshape(-1)

        df[f"{key}_true"] = true
        df[f"{key}_pred"] = pred
        df[f"{key}_error"] = pred - true

    df.to_csv(csv_path, index=False)

    print(f"Predictions saved to {csv_path}")


# ------------------------------------------------------------
# Inference
# ------------------------------------------------------------
def inference():
    ctx = initialise(build_model=False, load_path=config.SAVE_PATH)
    normalization = ctx["normalization"]
    X_train = ctx["X_train"]
    Y_train = ctx["Y_train"]
    X_val = ctx["X_val"]
    Y_val = ctx["Y_val"]
    X_test = ctx["X_test"]
    Y_test = ctx["Y_test"]

    model = ctx["model"]
    metadata = ctx["metadata"]
    history = ctx["history"]

    # Predictions
    train_pred, train_true = predict_dataset(model, X_train, Y_train)
    val_pred, val_true = predict_dataset(model, X_val, Y_val)
    test_pred, test_true = predict_dataset(model, X_test, Y_test)

    # Denormalize
    train_pred = denormalize_predictions(train_pred, normalization)
    train_true = denormalize_predictions(train_true, normalization)

    val_pred = denormalize_predictions(val_pred, normalization)
    val_true = denormalize_predictions(val_true, normalization)

    test_pred = denormalize_predictions(test_pred, normalization)
    test_true = denormalize_predictions(test_true, normalization)

    # Metrics
    train_results = evaluate(train_pred, train_true)
    val_results = evaluate(val_pred, val_true)
    test_results = evaluate(test_pred, test_true)

    # Save
    train_df = results_to_df(train_results)
    val_df = results_to_df(val_results)
    test_df = results_to_df(test_results)

    print(f"\n{metadata['model_version']} train")
    print(train_df)

    print(f"\n{metadata['model_version']} val")
    print(val_df)

    print(f"\n{metadata['model_version']} test")
    print(test_df)  

    save_results(config.RESULTS_FILE, metadata["model_version"], "train", train_df)
    save_results(config.RESULTS_FILE, metadata["model_version"], "val", val_df)
    save_results(config.RESULTS_FILE, metadata["model_version"], "test", test_df)

    save_predictions(
        os.path.join(config.predictions_dir, "arch_train_predictions.csv"),
        train_pred,
        train_true,
    )

    save_predictions(
        os.path.join(config.predictions_dir, "arch_val_predictions.csv"),
        val_pred,
        val_true,
    )

    save_predictions(
        os.path.join(config.predictions_dir, "arch_test_predictions.csv"),
        test_pred,
        test_true,
    )

    # Plot
    plot_loss(history, result_path=config.RESULTS_DIR)
    plot_fit(test_pred, test_true, result_path=config.RESULTS_DIR, type="test")
    plot_residuals(test_pred, test_true, result_path=config.RESULTS_DIR, type="test")
    plot_residuals_vs_true(test_pred, test_true, result_path=config.RESULTS_DIR, type="test")
    
    return (train_pred,val_pred,train_results,val_results,)


# ------------------------------------------------------------
# Run directly
# ------------------------------------------------------------

if __name__ == "__main__":
    inference()