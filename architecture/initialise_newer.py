import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split

import config_newer as config
from HP_pipeline import HeatPump
from losses import HeatPumpLoss

import norm_denorm as nd
from save_load import load_model


#------------------------------------------------------------------
# Initialise experiment
#------------------------------------------------------------------

def initialise(build_model=True, load_path=None):
    # Reproducibility
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    
    np.random.seed(config.SEED)
    tf.random.set_seed(config.SEED)

    # Load data
    train_data, header_map = nd.load_csv_with_header_map(config.TRAIN_PATH)
    test_data, test_map = nd.load_csv_with_header_map(config.TEST_PATH)

    # Inputs / Outputs
    X_data, X_map = nd.get_cols(train_data,config.X_COLS,header_map,)
    Y_data, Y_map = nd.get_cols(train_data,config.Y_COLS,header_map,)
    X_test, _ = nd.get_cols(test_data,config.X_COLS,test_map,)
    Y_test, _ = nd.get_cols(test_data,config.Y_COLS,test_map)

    # Train / Validation split
    X_train, X_val, Y_train, Y_val = train_test_split(X_data,Y_data,test_size=0.2,random_state=config.SEED,)

    # Normalization
    normalization = {
        "x_mean": np.mean(X_train, axis=0),
        "x_std": np.std(X_train, axis=0) + 1e-8,
        "y_mean": np.mean(Y_train, axis=0),
        "y_std": np.std(Y_train, axis=0) + 1e-8,
    }

    # When loading a trained model, use the normalisation it was trained with
    loaded_model, metadata, history = None, None, None
    if load_path is not None:
        loaded_model, normalization, metadata, history = load_model(load_path)
        normalization = {k: np.asarray(v) for k, v in normalization.items()}

    # Normalize
    X_train = nd.normalize(X_train,normalization["x_mean"],normalization["x_std"],)
    X_val = nd.normalize(X_val,normalization["x_mean"],normalization["x_std"],)
    X_test = nd.normalize(X_test,normalization["x_mean"],normalization["x_std"],)
    Y_train = nd.normalize(Y_train,normalization["y_mean"],normalization["y_std"],)
    Y_val = nd.normalize(Y_val,normalization["y_mean"],normalization["y_std"],)
    Y_test = nd.normalize(Y_test,normalization["y_mean"],normalization["y_std"],)

    # Convert targets to dictionaries
    output_keys = config.OUTPUT_KEYS

    def build_target_dict(Y):
        return {
            key: Y[:, i:i+1]
            for i, key in enumerate(output_keys)
            }

    # tf.data datasets
    train_dataset = (tf.data.Dataset
                     .from_tensor_slices((X_train.astype("float32"),build_target_dict(Y_train.astype("float32"))))
                     .cache()
                     .shuffle(len(X_train),seed=config.SEED,)
                     .batch(config.BATCH_SIZE, drop_remainder=True)
                     .prefetch(tf.data.AUTOTUNE)
    )

    val_dataset = (tf.data.Dataset
                   .from_tensor_slices((X_val.astype("float32"),build_target_dict(Y_val.astype("float32"))))
                   .cache()
                   .batch(config.BATCH_SIZE, drop_remainder=True)
                   .prefetch(tf.data.AUTOTUNE))

    # Build model
    if build_model:
        model = HeatPump(config)
        dummy = tf.zeros((1,len(config.X_COLS)),dtype=tf.float32,)
        model(dummy)

        loss_fn = HeatPumpLoss(config)

        optimizer = tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE)

    else:
        model, loss_fn, optimizer = loaded_model, None, None
    # Return experiment
    return {
        "model": model,
        "metadata": metadata,
        "history": history,
        "loss": loss_fn,
        "optimizer": optimizer,
        "normalization": normalization,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "X_train": X_train.astype("float32"),
        "Y_train": build_target_dict(Y_train.astype("float32")),
        "X_val": X_val.astype("float32"),
        "Y_val": build_target_dict(Y_val.astype("float32")),
        "X_test": X_test.astype("float32"),
        "Y_test": build_target_dict(Y_test.astype("float32")),

    }