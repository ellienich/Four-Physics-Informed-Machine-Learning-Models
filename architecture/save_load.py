import json
import os
from datetime import datetime

import numpy as np
import tensorflow as tf

from HP_pipeline import HeatPump
import config_newer as config

#------------------------------------------------------------------
# Versioning
#------------------------------------------------------------------

def create_version():
    return datetime.now().strftime("version_%Y%m%d_%H%M%S")


#------------------------------------------------------------------
# Save model
#------------------------------------------------------------------

def save_model(model, normalization, history, config):
    version = create_version()
    model_dir = os.path.join(config.MODEL_DIR, version)
    os.makedirs(model_dir, exist_ok=True)

 
    # Weights
    model.save_weights(os.path.join(model_dir, "weights.weights.h5"))

 
    # Normalization
    np.savez(
        os.path.join(model_dir, "normalization.npz"),
        **normalization,
    )

 
    # Config snapshot
    metadata = {
        "model_version": version,
        "date": datetime.now().isoformat(),
        "tensorflow_version": tf.__version__,
        "x_columns": config.X_COLS,
        "y_columns": config.Y_COLS,
        "output_keys": config.OUTPUT_KEYS,
        "active_modules": config.ACTIVE_MODULES,
        "active_constraints": config.ACTIVE_CONSTRAINS,
        "network":{
            "pressure":config.PRESSURE_NET,
            "enthalpy":config.ENTHALPY_NET,
            "mdot":config.MDOT_NET,
            "power":config.POWER_NET
            },
        "training":{
            "learning_rate":config.LEARNING_RATE,
            "batch_size":config.BATCH_SIZE,
            "epochs":config.EPOCHS,
            "patience":config.PATIENCE,
            "dropout":config.DROPOUT_RATE,
            "activation":config.ACTIVATION,
            "l2":config.L2,
            "seed": config.SEED
            }
    }

    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(metadata,f,indent=4,)
    
 
    # Training history
    with open(os.path.join(model_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=4)

    print(f"\nSaved model to {model_dir}")
    return version

#------------------------------------------------------------------
# Load model
#------------------------------------------------------------------

def load_model(save_path):
    """
    Load a previously trained model.
    """
    # Load metadata
    with open(os.path.join(save_path, "config.json"), "r") as f:
        metadata = json.load(f)

 
    # Restore configuration
    config.X_COLS = metadata["x_columns"]
    config.Y_COLS = metadata["y_columns"]
    config.OUTPUT_KEYS = metadata["output_keys"]

    config.ACTIVE_MODULES = metadata["active_modules"]
    config.ACTIVE_CONSTRAINS = metadata["active_constraints"]

    config.PRESSURE_NET = metadata["network"]["pressure"]
    config.ENTHALPY_NET = metadata["network"]["enthalpy"]
    config.MDOT_NET = metadata["network"]["mdot"]
    config.POWER_NET = metadata["network"]["power"]

    config.LEARNING_RATE = metadata["training"]["learning_rate"]
    config.BATCH_SIZE = metadata["training"]["batch_size"]
    config.EPOCHS = metadata["training"]["epochs"]
    config.PATIENCE = metadata["training"]["patience"]

    config.DROPOUT_RATE = metadata["training"]["dropout"]
    config.ACTIVATION = metadata["training"]["activation"]
    config.L2 = metadata["training"]["l2"]
    config.SEED = metadata["training"]["seed"]

 
    # Load history
    with open(os.path.join(save_path, "history.json"), "r") as f:
        history = json.load(f)

 
    # Build model
    model = HeatPump(config)

    dummy = tf.zeros(
        (1, len(config.X_COLS)),
        dtype=tf.float32,
    )

    model(dummy)

 
    # Load weights
    model.load_weights(
        os.path.join(save_path, "weights.weights.h5")
    )

 
    # Load normalization
    norm = np.load(
        os.path.join(save_path, "normalization.npz"),
        allow_pickle=True,
    )

    normalization = {
        key: norm[key]
        for key in norm.files
    }

    print(f"\nLoaded model from\n{save_path}")

    return model, normalization, metadata, history