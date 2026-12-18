import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import numpy as np

from save_load import save_model

from initialise_newer import initialise
import config_newer as config

#------------------------------------------------------------------
# Train step
#------------------------------------------------------------------
# @tf.function
def _train_step(model, loss_fn, optimizer, x_batch, y_batch):
    with tf.GradientTape() as tape:
        predictions = model(x_batch, training=True)
        loss, loss_dict = loss_fn(predictions, y_batch, x_batch)
        if model.losses:
            loss += tf.add_n(model.losses)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss, loss_dict
train_step = tf.function(_train_step)

# @tf.function
def _val_step(model, loss_fn, x_batch, y_batch):
    predictions = model(x_batch, training=False)
    loss, loss_dict = loss_fn(predictions, y_batch, x_batch)
    return loss, loss_dict
val_step = tf.function(_val_step)

#------------------------------------------------------------------
# Gradient Debugging (new helper function)
#------------------------------------------------------------------
def debug_gradients(model, loss_fn, x_batch, y_batch):
    with tf.GradientTape(persistent=True) as tape:
        predictions = model(x_batch, training=True)
        total_loss, loss_dict = loss_fn(predictions, y_batch, x_batch)
        if model.losses:
            total_loss += tf.add_n(model.losses)

    # Compute gradients for total loss and individual loss terms
    trainable_vars = model.trainable_variables
    total_grads = tape.gradient(total_loss, trainable_vars)

    # Compute gradients for each loss term
    loss_grads = {}
    for loss_name, loss_value in loss_dict.items():
        if loss_name != "total":
            grads = tape.gradient(loss_value, trainable_vars)
            loss_grads[loss_name] = grads

    # Print gradient norms
    print("\n==== GRADIENT NORMS ====")
    for i, var in enumerate(trainable_vars):
        g_total = total_grads[i]
        print(f"\n{var.name}")
        print(f"  Total gradient norm: {tf.linalg.global_norm([g_total]).numpy():.6f}")

        for loss_name, g_loss_list in loss_grads.items():
            if g_loss_list is not None and i < len(g_loss_list):
                g_loss = g_loss_list[i]
                if g_loss is not None:
                    print(f"  {loss_name} gradient norm: {tf.linalg.global_norm([g_loss]).numpy():.6f}")
                else:
                    print(f"  {loss_name} gradient norm: None")
            else:
                print(f"  {loss_name} gradient norm: None")

    del tape

#------------------------------------------------------------------
# Validation
#------------------------------------------------------------------

def validate(model, dataset, loss_fn):
    running_loss = tf.constant(0.0)
    running_loss_dict = {key: tf.constant(0.0) for key in ["pressure", "mdot", "physics", "total"]}
    n_batches = 0

    for x_batch, y_batch in dataset:
        loss, loss_dict = val_step(model, loss_fn, x_batch, y_batch)
        running_loss += loss
        for key in running_loss_dict:
            if key in loss_dict:
                running_loss_dict[key] += loss_dict[key]
        n_batches += 1

    avg_loss = (running_loss / n_batches).numpy()
    avg_loss_dict = {key: (running_loss_dict[key] / n_batches).numpy() for key in running_loss_dict}
    return avg_loss, avg_loss_dict

#------------------------------------------------------------------
# Train
#------------------------------------------------------------------

def train():
    # Initialise everything
    ctx = initialise()

    model = ctx["model"]
    loss_fn = ctx["loss"]
    optimizer = ctx["optimizer"]
    train_dataset = ctx["train_dataset"]
    val_dataset = ctx["val_dataset"]

    # History
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_loss_dict": {key: [] for key in ["pressure", "mdot", "physics", "total"]},
        "val_loss_dict": {key: [] for key in ["pressure", "mdot", "physics", "total"]}
    }
    best_val = np.inf
    patience_counter = 0

    # Epoch Loop
    for epoch in range(config.EPOCHS):
        running_loss = tf.constant(0.0)
        running_loss_dict = {key: tf.constant(0.0) for key in ["pressure", "mdot", "physics", "total"]}
        n_batches = 0

        for x_batch, y_batch in train_dataset:
            loss, loss_dict = train_step(model, loss_fn, optimizer, x_batch, y_batch)
            running_loss += loss
            for key in running_loss_dict:
                if key in loss_dict:
                    running_loss_dict[key] += loss_dict[key]
            
            n_batches += 1

        train_loss = (running_loss / n_batches).numpy()
        train_loss_dict = {key: (running_loss_dict[key] / n_batches).numpy() for key in running_loss_dict}
        val_loss, val_loss_dict = validate(model,val_dataset,loss_fn,)

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        for key in history["train_loss_dict"]:
            if key in train_loss_dict:
                history["train_loss_dict"][key].append(float(train_loss_dict[key]))
            if key in val_loss_dict:
                history["val_loss_dict"][key].append(float(val_loss_dict[key]))

        if epoch == 0 or (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{config.EPOCHS} - Train: {train_loss:.6f}     Validation: {val_loss:.6f}")
        
        # debug_gradients(model, loss_fn, x_batch, y_batch)

        # Early stopping
        if val_loss < best_val - config.MIN_DELTA:
            best_val = val_loss
            patience_counter = 0

            best_weights = model.get_weights()

        else:
            patience_counter += 1

        if (config.EARLY_STOPPING and patience_counter >= config.PATIENCE):
            print(f"\nEarly stopping at epoch {epoch+1}.")
            break


    # Restore best model-
    if best_weights is not None:
        model.set_weights(best_weights)
        print('Restored best model weights.')

    version = save_model(model=model,normalization=ctx["normalization"], history=history, config=config,)
    
    return model, history

#------------------------------------------------------------------
# Run directly
#------------------------------------------------------------------
if __name__ == "__main__":
    model, history = train()