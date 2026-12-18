import pandas as pd
from initialise_NN_correction import *
import functions_correction as fn
# Load model
load_file  = os.path.join(load_path, "model.keras")
model = tf.keras.models.load_model(load_file)
print("Model loaded from:", load_file)

SAVE_PREDICTIONS = True

config = model.get_config()
print("config")
print(config)

os.makedirs(results_path, exist_ok=True)

# Evaluate model
print("Train evaluation")
fn.evaluate_model(model, X_train_norm, Y_train_norm, SIM_train, EXP_train, version, "train", save_predictions=SAVE_PREDICTIONS)
print("Val evaluation")
fn.evaluate_model(model, X_val_norm, Y_val_norm, SIM_val, EXP_val, version, "val", save_predictions=SAVE_PREDICTIONS)
print("Test evaluation")
fn.evaluate_model(model, X_test_norm, Y_test_norm, SIM_test, EXP_test, version, "test", save_predictions=SAVE_PREDICTIONS)