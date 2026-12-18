import pandas as pd
from initialise_NN import *
import functions as fn
# Load model
load_file  = os.path.join(load_path, "model.keras")
model = tf.keras.models.load_model(load_file)
print("Model loaded from:", load_file)

config = model.get_config()
print("config")
print(config)

os.makedirs(results_path, exist_ok=True)

SAVE_PREDICTIONS = False

# Evaluate model
print("Train evaluation")
fn.evaluate_model(model, X_train_norm, Y_train_norm, version, "train", save_predictions=SAVE_PREDICTIONS)
print("Val evaluation")
fn.evaluate_model(model, X_val_norm, Y_val_norm, version, "val", save_predictions=SAVE_PREDICTIONS)
print("Test evaluation")
fn.evaluate_model(model, X_test_norm, Y_test_norm, version, "test", save_predictions=SAVE_PREDICTIONS)