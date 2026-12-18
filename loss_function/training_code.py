# ----------------------------------------------------------------
# Import libraries
# ----------------------------------------------------------------
import tensorflow as tf

from initialise_PINN import *

## ----------------------------------------------------------------
## Initialise model
## ----------------------------------------------------------------
# Initialise model
comp_model = compressor_PINN(hyperparameters = hyperparameters,
                             normalization = normalization, 
                             physics=PHYSICS, ad_lr=LR, 
                             gradnorm=GRADNORM, 
                             save_path=save_path)
print(f"Model initialised with physics={comp_model.physics}, ad_lr={comp_model.LR} and gradnorm={comp_model.GRADNORM}")

## -----------------------------------------------   -----------------
## Build Batch Datasets
## ----------------------------------------------------------------
batch_size = hyperparameters["batch_size"]

train_dataset = (
    tf.data.Dataset.from_tensor_slices((X_train_norm, Y_train_norm))
    .shuffle(buffer_size=len(X_train), seed=SEED)
    .batch(batch_size, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

val_dataset = (
    tf.data.Dataset.from_tensor_slices((X_val_norm, Y_val_norm))
    .batch(batch_size, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

## ----------------------------------------------------------------
## Train model
## ----------------------------------------------------------------
# Train model
comp_model.fit(train_dataset, val_dataset)
print("Model training complete")

# Save model
if save_model is True:
    comp_model.save(save_path, versioning=True)
    print(f"Model and training metadata saved to: {save_path}")