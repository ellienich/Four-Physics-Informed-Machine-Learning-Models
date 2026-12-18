# ----------------------------------------------------------------
# Import libraries
# ----------------------------------------------------------------
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers, regularizers
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
import seaborn as sns 
import matplotlib.pyplot as plt 
import math

sns.set_palette("colorblind", color_codes=True)

import os
import json 
import datetime

## ---------------------------------------------------------------
## Class to replace Lambda layers
## ---------------------------------------------------------------
@tf.keras.utils.register_keras_serializable()
class SliceLayer(tf.keras.layers.Layer):
    def __init__(self, index, **kwargs):
        super().__init__(**kwargs)
        self.index = index

    def call(self, inputs):
        return inputs[:, self.index:self.index + 1]

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 1)

    def get_config(self):
        config = super().get_config()
        config.update({"index": self.index})
        return config
    
# ----------------------------------------------------------------
# Class for PINN
# ----------------------------------------------------------------
class compressor_PINN_base():
    """
    Description
    """

    ## --------------------------------------------------------------
    ## Initialisation function
    ## --------------------------------------------------------------

    def __init__(self, hyperparameters, normalization, physics=None, ad_lr=None, gradnorm=None, save_path=None, load_path=None):
        
        ## Switch between PINN and NN
        if physics is None:
            raise ValueError("Physics flag not set")
        else: 
            self.physics = bool(physics)

        ## Switch between adaptive learning rate or not
        if ad_lr is None:
            raise ValueError("Adaptive LR flag not set")
        else: 
            self.LR = bool(ad_lr)

        ## Switch between PINN and NN
        if gradnorm is None:
            raise ValueError("GradNorm flag not set")
        else: 
            self.GRADNORM = bool(gradnorm)

        ## Save path
        self.save_path = save_path
        self.load_path = load_path
        self.timestamp = None

        ## Logs
        # Loss
        self.total_loss_log = []
        self._per_term_losses = {}
        self.NN_loss_log = []
        self.physics_loss_log = []
        self.val_total_loss_log = []
        self.val_NN_loss_log = []
        self.val_physics_loss_log = []

        ## Load flag
        if load_path is not None:
            self.load(load_path)
            return

        ## If load is None will build model using following code
        ## Layers
        self.NN_layers = []
        self.physics_layers = {}

        ## Import hyperparameters
        self.data_indices = hyperparameters["data_indices"]
        self.input_dim = hyperparameters["input_dim"]
        self.nn_names = hyperparameters["nn_names"] 
        self.physics_pairs = hyperparameters["physics_pairs"] 
        self.NN_layers_size = hyperparameters["NN_layers"]
        self.physics_layers_size = hyperparameters["Physics_layers"]
        self.activation = hyperparameters["activation"]
        self.dropout_rate = hyperparameters["dropout_rate"]
        self.l2 = hyperparameters["l2"]
        self.learning_rate = hyperparameters["learning_rate"]
        self.physics_weight = hyperparameters["physics_weight"]
        self.batch_size = hyperparameters["batch_size"]
        self.epochs = hyperparameters["epochs"]
        self.loss = hyperparameters["loss"]
        self.initializer = hyperparameters["initializer"]
        self.early_stopping = hyperparameters["early_stopping"]
        self.patience = hyperparameters["patience"]
        self.min_delta = hyperparameters["min_delta"]
        self.SEED = hyperparameters["SEED"]

        ## Import normalisation parameters
        self.y_mean = tf.constant(normalization["y_mean"], dtype=tf.float32)
        self.y_std  = tf.constant(normalization["y_std"],  dtype=tf.float32)
        self.x_mean = tf.constant(normalization["x_mean"], dtype=tf.float32)
        self.x_std  = tf.constant(normalization["x_std"],  dtype=tf.float32)

        ## Adaptive physics weight
        if gradnorm is True:
            if isinstance(hyperparameters['physics_weight'], dict):
                self.physics_weight = {
                    physics_name: tf.Variable(weight, dtype=tf.float32, trainable=False)
                    for physics_name, weight in hyperparameters['physics_weight'].items()
                }
                self._loss0_physics = {
                    name: tf.Variable(0.0, trainable=False, dtype=tf.float32)
                    for name in hyperparameters['physics_weight']
                }
                self._gradnorm_initialised = {name: False for name in hyperparameters['physics_weight']}
            else:
                self.physics_weight = tf.Variable(hyperparameters['physics_weight'], dtype=tf.float32, trainable=False)
                self._loss0_physics = tf.Variable(0.0, trainable=False, dtype=tf.float32)
                self._gradnorm_initialised = False

            self.gradnorm_alpha = hyperparameters['gradnorm_alpha']
            self.gradnorm_ema = hyperparameters['gradnorm_ema']

            self._loss0_data = tf.Variable(0.0, trainable=False, dtype=tf.float32)

        ## Adaptive Learning rate
        if ad_lr is True:
            self.learning_rate = hyperparameters['learning_rate']
            self.lr_min = hyperparameters['lr_min']
            self.warmup_epochs = hyperparameters['warmup_epochs']

        ## Define optimiser
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)


    ## --------------------------------------------------------------
    ## Normalisation and denormalisation of physical units
    ## --------------------------------------------------------------
    
    def normalize(self, inputs, mean, std):
        """
        Normalises input using mean
        """
        norm = (inputs - mean) / std
        return norm
    
    def denorm(self, norm_inputs, mean, std):
        """  
        Denormalises input using mean
        """
        norm_inputs = tf.cast(norm_inputs, tf.float32)
        denorm = (norm_inputs * std) + mean
        return denorm
    
    ## --------------------------------------------------------------
    ## NN model
    ## --------------------------------------------------------------

    def data_model(self):
        """out_dim: dimension of output"""
        inputs = keras.Input(shape=(self.input_dim,))

        x = inputs
        for layer in self.NN_layers:
            x = layer(x)
        
        out = layers.Dense(len(self.nn_names), activation='linear', kernel_initializer=self.initializer)(x)
        return keras.Model(inputs, out)

    
    # --------------------------------------------------------------------------
    # Adaptive learning rate
    # --------------------------------------------------------------------------
    def _get_lr(self, epoch: int) -> float:
        """
        Linear warmup for `warmup_epochs`, then cosine decay to `lr_min`.
        """
        if epoch < self.warmup_epochs:
            # ramp from lr_min up to learning_rate
            return self.lr_min + (self.learning_rate - self.lr_min) * (epoch / self.warmup_epochs)

        # cosine decay from learning_rate down to lr_min
        progress = (epoch - self.warmup_epochs) / max(self.epochs - self.warmup_epochs, 1)
        cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.lr_min + (self.learning_rate - self.lr_min) * cosine
    
    # --------------------------------------------------------------------------
    # Adaptive physics weight (based on keeping gradients constant)
    # --------------------------------------------------------------------------
    def _update_physics_weight(self, name, data_loss, physics_loss, g_data, g_phys):
        """
        GradNorm weight update for one physics term.
        name=None for scalar mode; a physics name string for dict mode.
        """
        is_dict = isinstance(self.physics_weight, dict)
        weight    = self.physics_weight[name]   if is_dict else self.physics_weight
        loss0_phys = self._loss0_physics[name]  if is_dict else self._loss0_physics
        initialised = self._gradnorm_initialised[name] if is_dict else self._gradnorm_initialised

        norm_data = tf.linalg.global_norm(g_data)
        norm_phys = tf.linalg.global_norm(g_phys)

        if not initialised:
            self._loss0_data.assign(data_loss)
            loss0_phys.assign(physics_loss)
            if is_dict:
                self._gradnorm_initialised[name] = True
            else:
                self._gradnorm_initialised = True

        r_data = data_loss    / (self._loss0_data + 1e-8)
        r_phys = physics_loss / (loss0_phys      + 1e-8)
        r_mean = (r_data + r_phys) / 2.0

        self._loss0_data.assign(self.gradnorm_ema * self._loss0_data +
                                (1 - self.gradnorm_ema) * data_loss)
        loss0_phys.assign(self.gradnorm_ema * loss0_phys +
                          (1 - self.gradnorm_ema) * physics_loss)

        target_phys = r_phys / r_mean
        mean_norm = (norm_data + weight * norm_phys) / 2.0
        grad_norm_target_phys = mean_norm * (target_phys ** self.gradnorm_alpha)

        new_weight = tf.stop_gradient(weight * (grad_norm_target_phys / (norm_phys + 1e-8)))
        new_weight = tf.clip_by_value(new_weight, 1e-3, 1e3)
        weight.assign(new_weight)

    def _serialise_physics_weight(self):
        """Convert physics_weight to a JSON-serializable Python value."""
        w = self.physics_weight
        if isinstance(w, dict):
            return {k: float(v.numpy()) if isinstance(v, tf.Variable) else float(v)
                    for k, v in w.items()}
        elif isinstance(w, tf.Variable):
            return float(w.numpy())
        return w

    ## --------------------------------------------------------------
    ## Debug grads
    ## --------------------------------------------------------------
    def debug_gradients(self, x, y):

        with tf.GradientTape() as tape:
            loss_outputs = self.calc_loss(x, y)

            if self.physics:
                total_loss = loss_outputs[0]
            else:
                total_loss = loss_outputs

        all_vars = self.model.trainable_variables
        all_grads = tape.gradient(total_loss, all_vars)

        data_vars = self.data_net.trainable_variables
        physics_vars = self.physics_net.trainable_variables

        print("\n==== DATA MODEL GRADIENTS ====")
        for var, grad in zip(all_vars, all_grads):
            if any(var is dv for dv in data_vars):
                print(var.path, "->",
                    "None" if grad is None else tf.linalg.global_norm([grad]).numpy())

        print("\n==== PHYSICS MODEL GRADIENTS ====")
        for var, grad in zip(all_vars, all_grads):
            if any(var is pv for pv in physics_vars):
                print(var.path, "->",
                    "None" if grad is None else tf.linalg.global_norm([grad]).numpy())

    def debug_gradient_influence(self, x, y):

        with tf.GradientTape(persistent=True) as tape:
            loss_outputs = self.calc_loss(x, y)

            if self.physics:
                total_loss, mse_loss, physics_loss = loss_outputs
                w_physics_loss = self.physics_weight * physics_loss
            else:
                total_loss = loss_outputs
                mse_loss = None
                physics_loss = None
                w_physics_loss = None

        all_vars = self.model.trainable_variables

        total_grads = tape.gradient(total_loss, all_vars)
        mse_grads = None
        phys_grads = None
        w_phys_grads = None
        if self.physics and physics_loss is not None:
            mse_grads    = tape.gradient(mse_loss, all_vars)
            phys_grads   = tape.gradient(physics_loss, all_vars)
            w_phys_grads = tape.gradient(w_physics_loss, all_vars)

        data_vars = self.data_net.trainable_variables
        physics_vars = self.physics_net.trainable_variables

        none_list = [None] * len(all_vars)

        print("\n==== DATA MODEL GRADIENT NORMS ====")
        for var, g_total, g_mse, g_phys, g_wphys in zip(
                all_vars, total_grads,
                mse_grads    if mse_grads    is not None else none_list,
                phys_grads   if phys_grads   is not None else none_list,
                w_phys_grads if w_phys_grads is not None else none_list):
            if any(var is dv for dv in data_vars):
                print(f"\n{var.path}")
                print("  total           :", None if g_total  is None else tf.linalg.global_norm([g_total]).numpy())
                print("  data            :", None if g_mse    is None else tf.linalg.global_norm([g_mse]).numpy())
                print("  physics (unwt)  :", None if g_phys   is None else tf.linalg.global_norm([g_phys]).numpy())
                print("  physics (wtd)   :", None if g_wphys  is None else tf.linalg.global_norm([g_wphys]).numpy())

        print("\n==== PHYSICS MODEL GRADIENT NORMS ====")
        for var, g_total, g_mse, g_phys, g_wphys in zip(
                all_vars, total_grads,
                mse_grads    if mse_grads    is not None else none_list,
                phys_grads   if phys_grads   is not None else none_list,
                w_phys_grads if w_phys_grads is not None else none_list):
            if any(var is pv for pv in physics_vars):
                print(f"\n{var.path}")
                print("  total           :", None if g_total  is None else tf.linalg.global_norm([g_total]).numpy())
                print("  data            :", None if g_mse    is None else tf.linalg.global_norm([g_mse]).numpy())
                print("  physics (unwt)  :", None if g_phys   is None else tf.linalg.global_norm([g_phys]).numpy())
                print("  physics (wtd)   :", None if g_wphys  is None else tf.linalg.global_norm([g_wphys]).numpy())

                if not self.physics:
                    if g_total is not None and tf.reduce_sum(tf.abs(g_total)) > 0:
                        print("WARNING: Physics model has non-zero gradients even though physics=False!")

        del tape
    ## --------------------------------------------------------------
    ## Physics loss
    ## --------------------------------------------------------------

    def calc_loss(self, X_batch, y_batch):
        # Predict 
        y_norm = self.model(X_batch, training=True)
        # print("y_norm:", y_norm)
        y_batch = tf.cast(y_batch, tf.float32)

        # Data loss
        y_data = tf.concat([y_norm[name] for name in self.nn_names], axis=1)
        mse_loss = self.loss(y_batch, y_data)

        physics_loss = 0.0
        w_physics_loss = 0.0
        self._per_term_losses = {}

        for data_name, physics_name in self.physics_pairs:
            residual = y_batch[:, self.data_indices[data_name]] - tf.squeeze(y_norm[physics_name], axis=1)
            individual_loss = tf.math.sqrt(tf.reduce_mean(tf.square(residual)))
            self._per_term_losses[physics_name] = individual_loss

            if isinstance(self.physics_weight, dict):
                w_physics_loss += self.physics_weight[physics_name] * individual_loss
                physics_loss += individual_loss
            else:
                physics_loss += individual_loss

        # Total loss
        if not isinstance(self.physics_weight, dict):
            w_physics_loss = self.physics_weight * physics_loss

        total_loss = w_physics_loss + mse_loss

        if self.physics == True:
            return total_loss, mse_loss, physics_loss
        else:
            return mse_loss
    ## --------------------------------------------------------------
    ## Batch training
    ## --------------------------------------------------------------
    @tf.function
    def _val_step(self, X_batch, y_batch):
        return self.calc_loss(X_batch, y_batch)
    
    @tf.function
    def train_step(self, X_batch, y_batch):
        ref_weights = self.data_net.layers[-1].trainable_variables

        with tf.GradientTape(persistent=True) as tape: 
            losses = self.calc_loss(X_batch, y_batch)

        if self.physics == True:
            total_loss, mse_loss, physics_loss = losses
        else:
            total_loss = losses
        
        grads = tape.gradient(total_loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        
        # GradNorm
        if self.GRADNORM == True:
            g_data = tape.gradient(mse_loss, ref_weights)
            if isinstance(self.physics_weight, dict):
                for name, term_loss in self._per_term_losses.items():
                    g_phys_i = tape.gradient(term_loss, ref_weights)
                    self._update_physics_weight(name, mse_loss, term_loss, g_data, g_phys_i)
            else:
                g_phys = tape.gradient(physics_loss, ref_weights)
                self._update_physics_weight(None, mse_loss, physics_loss, g_data, g_phys)
        del tape
        return losses

    ## --------------------------------------------------------------    
    ## Training function
    ## --------------------------------------------------------------
    def fit(self, train_dataset, val_dataset):
        #Initialise early stopping variables
        best_val_loss = np.inf
        patience_counter = 0
        early_stop_triggered = False
        best_weights = None

        # # Check gradients
        # xb, yb = next(iter(train_dataset))

        # print("Check gradient flow")
        # self.debug_gradients(xb, yb)
        # self.debug_gradient_influence(xb, yb)

        # Epoch loop
        for epoch in range(self.epochs):
            # Update learning rate
            if self.LR == True:
                new_lr = self._get_lr(epoch)
                self.optimizer.learning_rate.assign(new_lr)
            
            # Training loop
            for X_batch, y_batch in train_dataset:
                losses = self.train_step(X_batch, y_batch)
            
            if self.physics == True:
                total_loss, mse_loss, physics_loss = losses
                self.total_loss_log.append(float(total_loss.numpy()))
                self.NN_loss_log.append(float(mse_loss.numpy()))
                self.physics_loss_log.append(float(physics_loss.numpy()))
            else:
                total_loss = losses
                self.total_loss_log.append(float(total_loss.numpy()))

            # Validation loop
            val_losses = []
            for X_val_batch, y_val_batch in val_dataset:
                val_loss = self._val_step(X_val_batch, y_val_batch)
                val_losses.append(val_loss)

            if self.physics == True:
                val_total_loss, val_mse_loss, val_physics_loss = tf.reduce_mean(val_losses, axis=0)
                self.val_total_loss_log.append(float(val_total_loss.numpy()))
                self.val_NN_loss_log.append(float(val_mse_loss.numpy()))
                self.val_physics_loss_log.append(float(val_physics_loss.numpy()))
                current_val_loss = val_total_loss
            else:
                current_val_loss = tf.reduce_mean(val_losses, axis=0)
                self.val_total_loss_log.append(float(current_val_loss.numpy()))

            if epoch == 0 or (epoch % 50 == 0):
                print(f"Epoch {epoch+1} / {self.epochs} \n Loss: {self.total_loss_log[-1]}, Val Loss: {self.val_total_loss_log[-1]}")


            # Early stopping
            if self.early_stopping:
                if current_val_loss < best_val_loss - self.min_delta:
                    best_val_loss = current_val_loss
                    patience_counter = 0

                    # Save best weights 
                    best_weights = self.model.get_weights()

                else:
                    patience_counter += 1

                if patience_counter >= self.patience:
                    print(f"Early stopping triggered at epoch {epoch+1}")
                    early_stop_triggered = True
                    break
        
        if early_stop_triggered and best_weights is not None: 
            self.model.set_weights(best_weights) 
            print("Restored best model weights after early stopping")

        return self.model
    
    ## --------------------------------------------------------------
    ## RESUME TRAINING
    ## --------------------------------------------------------------

    def resume_training(self):
        """
        Continues training from the last saved epoch.
        """

        start = getattr(self, "start_epoch", 0)

        print(f"Resuming training from epoch {start + 1}")

        for epoch in range(start, self.epochs):

            # Training loop
            for X_batch, y_batch in self.train_dataset:
                losses = self.train_step(X_batch, y_batch)

            # Logging
            if self.physics:
                total_loss, mse_loss, physics_loss = losses
                self.total_loss_log.append(float(total_loss))
                self.NN_loss_log.append(float(mse_loss))
                self.physics_loss_log.append(float(physics_loss))
            else:
                total_loss = losses
                self.total_loss_log.append(float(total_loss))

            # Validation
            for X_val, y_val in self.val_dataset:
                val_losses = self.calc_loss(X_val, y_val)

            if self.physics:
                val_total, val_mse, val_phys = val_losses
                self.val_total_loss_log.append(float(val_total))
                self.val_NN_loss_log.append(float(val_mse))
                self.val_physics_loss_log.append(float(val_phys))
            else:
                self.val_total_loss_log.append(float(val_losses))

            print(f"Epoch {epoch+1}/{self.epochs} complete")

    ## --------------------------------------------------------------
    ## Save function
    ## --------------------------------------------------------------

    def save(self, save_path=None, versioning=True):
        """
        Saves:
        - trained joint model
        - hyperparameters
        - normalization statistics
        - training logs
        """
        # Save path
        if save_path is None:
            save_path = self.save_path

        if save_path is None:
            raise ValueError("Save path must be specified either during initialization or as an argument to the save method.")
        
        # Versioning
        if versioning:
            self.timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(save_path, f"version_{self.timestamp}")
        else:
            path = save_path

        os.makedirs(path, exist_ok=True)

        # 1. Save the trained model
        model_path = os.path.join(path, "joint_model.keras")
        self.model.save(model_path)

        # 2. Save hyperparameters
        with open(os.path.join(path, "hyperparameters.json"), "w") as f:
            json.dump({
                "data_indices": self.data_indices,
                "nn_names": self.nn_names,
                "physics_pairs": self.physics_pairs,
                "NN_layers": self.NN_layers_size,
                "Physics_layers": self.physics_layers_size,
                "activation": self.activation,
                "learning_rate": float(self.learning_rate),
                "dropout": float(self.dropout_rate),
                "l2": float(self.l2),
                "physics_weight": self._serialise_physics_weight(),
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "initializer": str(self.initializer),
                "loss": str(self.loss),
                "early_stopping": self.early_stopping,
                "patience": self.patience,
                "min_delta": self.min_delta,
                "model_name": getattr(self, 'MODEL_NAME', None) or type(self).__module__,
                "gradnrn": self.GRADNORM,
                "ad_lr": self.LR
            }, f, indent=4)

        # 3. Save normalization statistics
        with open(os.path.join(path, "normalization.json"), "w") as f:
            json.dump({
                "x_mean": self.x_mean.numpy().tolist(),
                "x_std": self.x_std.numpy().tolist(),
                "y_mean": self.y_mean.numpy().tolist(),
                "y_std": self.y_std.numpy().tolist()
            }, f, indent=4)

        # 4. Save training logs
        with open(os.path.join(path, "training_logs.json"), "w") as f:
            json.dump({
                "total_loss": self.total_loss_log,
                "NN_loss": self.NN_loss_log,
                "physics_loss": self.physics_loss_log,
                "val_total_loss": self.val_total_loss_log,
                "val_NN_loss": self.val_NN_loss_log,
                "val_physics_loss": self.val_physics_loss_log
            }, f, indent=4)
        
        # 5. Save training state
        with open(os.path.join(path, "training_state.json"), "w") as f:
            json.dump({
                "last_epoch": len(self.total_loss_log),
                "physics_weight": self._serialise_physics_weight()
            }, f, indent=4)

        # 6. Save optimizer weights
        opt_path = os.path.join(path, "optimizer.npz")
        opt_weights = self.optimizer.variables
        np.savez(opt_path, *[v.numpy() for v in opt_weights])

        print(f"Saved model {getattr(self, 'MODEL_NAME', None) or type(self).__module__} and metadata to: {path}")

    # --------------------------------------------------------------
    # SAVE RESULTS TO GLOBAL FILE
    # --------------------------------------------------------------
    def save_results(self, csv_path, version, type, results_df):
        # Read existing content
        if os.path.exists(csv_path):
            with open(csv_path, 'r') as f:
                existing_content = f.read()
        else:
            existing_content = ""
        
        # Open file
        with open(csv_path, 'a' if existing_content else 'w') as f:
            if existing_content and not existing_content.endswith('\n\n'):
                if existing_content.endswith('\n'):
                    f.write('\n')
                else:
                    f.write('\n\n')   

            f.write(f"{version} {type}\n")
            
            headers = ','.join(results_df.columns)
            f.write(f", {headers}\n")
            
            # Write data rows
            results_df.to_csv(f, header=False, index=True)
        
        print(f"{type} results saved to {csv_path} with name {version}")


    # --------------------------------------------------------------
    # LOAD TRAINED MODEL
    # --------------------------------------------------------------
    CUSTOM_OBJECTS = {}

    @classmethod
    def load(cls, load_path=None, physics=None):
        """
        Loads:
        - trained joint model
        - hyperparameters
        - normalization statistics
        - training logs
        """
        self = cls.__new__(cls)

        self.load_path = load_path
        self.save_path = None
        self.physics = physics
        
        # 1. Load model
        model_path = os.path.join(load_path, "joint_model.keras")
        self.model = tf.keras.models.load_model(model_path, 
                                                custom_objects=cls.CUSTOM_OBJECTS, safe_mode=False)

        # 2. Load hyperparameters
        with open(os.path.join(load_path, "hyperparameters.json"), "r") as f:
            hp = json.load(f)

        self.data_indices = hp["data_indices"]
        self.nn_names = hp["nn_names"]
        self.physics_pairs = hp["physics_pairs"]
        self.NN_layers_size = hp["NN_layers"]
        self.physics_layers_size = hp["Physics_layers"]
        self.activation = hp["activation"]
        self.learning_rate = hp["learning_rate"]
        self.physics_weight = hp["physics_weight"]
        self.batch_size = hp["batch_size"]
        self.epochs = hp["epochs"]
        self.GRADNORM = hp.get("gradnrn", False)
        self.LR = hp.get("ad_lr", False)

        # 3. Load normalization
        with open(os.path.join(load_path, "normalization.json"), "r") as f:
            norm = json.load(f)

        self.x_mean = tf.constant(norm["x_mean"], dtype=tf.float32)
        self.x_std  = tf.constant(norm["x_std"],  dtype=tf.float32)
        self.y_mean = tf.constant(norm["y_mean"], dtype=tf.float32)
        self.y_std  = tf.constant(norm["y_std"],  dtype=tf.float32)

        # 4. Load logs
        with open(os.path.join(load_path, "training_logs.json"), "r") as f:
            logs = json.load(f)

        self.total_loss_log = logs["total_loss"]
        self.NN_loss_log = logs["NN_loss"]
        self.physics_loss_log = logs["physics_loss"]
        self.val_total_loss_log = logs["val_total_loss"]
        self.val_NN_loss_log = logs["val_NN_loss"]
        self.val_physics_loss_log = logs["val_physics_loss"]

        # 5. Load training state
        with open(os.path.join(load_path, "training_state.json"), "r") as f:
            state = json.load(f)

        self.model_name = hp.get("model_name", None)

        self.start_epoch = state["last_epoch"]
        saved_weight = state.get("physics_weight", 1.0)
        if isinstance(saved_weight, dict):
            self.physics_weight = {
                name: tf.Variable(w, dtype=tf.float32, trainable=False)
                for name, w in saved_weight.items()
            }
            self._loss0_physics = {
                name: tf.Variable(0.0, trainable=False, dtype=tf.float32)
                for name in saved_weight
            }
            self._gradnorm_initialised = {name: False for name in saved_weight}
        else:
            self.physics_weight = tf.Variable(saved_weight, dtype=tf.float32, trainable=False)
            self._loss0_physics = tf.Variable(0.0, trainable=False, dtype=tf.float32)
            self._gradnorm_initialised = False
        self._loss0_data = tf.Variable(0.0, trainable=False, dtype=tf.float32)

        # 6. Load optimizer weights
        opt_path = os.path.join(load_path, "optimizer.npz")
        opt_weights = np.load(opt_path, allow_pickle=True)
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
        self.optimizer.build(self.model.trainable_variables)
        self.optimizer.set_weights([opt_weights[key] for key in opt_weights])

        self.NN_layers = None
        self.physics_layers = None
        self.data_net = None
        self.physics_net = None

        print(f"Loaded model: {self.model_name} with grandnorm {self.GRADNORM} and adaprive lr {self.LR} from: {load_path}")
        return self
    
    ## --------------------------------------------------------------
    ## Evaluation function
    ## --------------------------------------------------------------
    def pred_dict_to_array(self, pred_dict, names):
        """Convert a dict of predictions to a numpy array in the order of names."""
        return np.column_stack([np.asarray(pred_dict[name]) for name in names])

    def evaluate_model(self, Y_pred, Y_true, var_names=None, physics_predictions=None):
        """
        Evaluates the model and returns a pandas DataFrame with rows as variables
        (including physics models) and columns as metrics.
        """
        Y_true_np = np.asarray(Y_true)
        Y_pred_np = np.asarray(Y_pred)

        n_vars = Y_true_np.shape[1]

        # Auto-generate variable names if not provided
        if var_names is None:
            var_names = [f"Variable_{i}" for i in range(n_vars)]

        # Build lookup for physics predictions
        physics_lookup = {}
        if physics_predictions is not None:
            for entry in physics_predictions:
                idx = entry["index"]
                physics_lookup[idx] = {
                    "values": np.asarray(entry["values"]).reshape(-1),
                    "label": entry.get("label", f"Physics_{idx}")
                }

        # Helper to compute metrics
        def compute_metrics(y_true, y_pred):
            return {
                "MSE": mean_squared_error(y_true, y_pred),
                "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
                "RRMSE": np.sqrt(mean_squared_error(y_true, y_pred)) / (np.mean(y_true) + 1e-8) * 100,
                "R2": r2_score(y_true, y_pred),
                "MAPE": 100 * mean_absolute_percentage_error(y_true, y_pred)
            }

        # Collect rows for DataFrame
        rows = []
        index = []

        # Overall metrics (NN only)
        rows.append(compute_metrics(Y_true_np, Y_pred_np))
        index.append("Total")

        # Per-variable metrics
        for i in range(n_vars):
            # NN metrics
            rows.append(compute_metrics(Y_true_np[:, i], Y_pred_np[:, i]))
            index.append(var_names[i])

            # Physics metrics (if available)
            if i in physics_lookup:
                phys = physics_lookup[i]
                rows.append(compute_metrics(Y_true_np[:, i], phys["values"]))
                index.append(phys["label"])

        # Build DataFrame
        df = pd.DataFrame(rows, index=index, columns=["MSE", "RMSE", "RRMSE", "R2", "MAPE"])

        return df

    ## --------------------------------------------------------------
    ## Plot function
    ## --------------------------------------------------------------

    def plot_loss(self, result_path=None):
        """
        Plots training and validation loss curves.
        """
        #print("physics =", self.physics, type(self.physics))
        ## x-axis: epochs
        epochs = range(1, len(self.total_loss_log) + 1)

        ## Loss plots
        # Total Loss
        plt.figure(figsize=(12, 6))
        plt.plot(epochs, self.total_loss_log, label='Training Total Loss', color='g' )
        plt.plot(epochs, self.val_total_loss_log, label='Validation Total Loss', color=(0.80, 0.40, 0.0))
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Total Loss over Epochs')
        plt.legend()
        plt.tight_layout()

        if result_path is not None:
            name = "loss_plot.png"
            spath = os.path.join(result_path, name)
            plt.savefig(spath)

        plt.show()

        # Physics Loss
        if self.physics == True:
            plt.figure(figsize=(12, 6))
            plt.plot(epochs, self.physics_loss_log, label='Training Physics Loss', color=(0.0, 0.60, 0.50), linestyle='--')
            plt.plot(epochs, self.val_physics_loss_log, label='Validation Physics Loss', color=(0.80, 0.40, 0.0), linestyle='--')
            plt.plot(epochs, self.NN_loss_log, label='Training NN Loss', color=(0.0, 0.60, 0.50), linestyle=':')
            plt.plot(epochs, self.val_NN_loss_log, label='Validation NN Loss', color=(0.80, 0.40, 0.0), linestyle=':')
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.title('Physics Loss over Epochs')
            plt.legend()
            plt.tight_layout()

            if result_path is not None:
                name = "loss_plot.png"
                spath = os.path.join(result_path, name)
                plt.savefig(spath)

            plt.show()
        else:
            pass

    def plot_fit(self, Y_pred, Y_true, result_path=None, type=None,
                var_names=None, physics_predictions=None):
        """
        Generic plotting function for true vs predicted values.
        Assumes all inputs are already denormalised.

        Parameters
        ----------
        Y_pred : array (N, M)
            Model predictions (denormalised).
        Y_true : array (N, M)
            Ground truth values (denormalised).
        result_path : str or None
            Folder to save plots.
        type : str or None
            Tag for filenames.
        var_names : list of str or None
            Names for each output variable.
        physics_predictions : list of dicts or None
            Each dict must contain:
                - "index": int (variable index)
                - "values": array (N, 1) physics prediction
                - "label": str (optional legend label)
        """

        n_vars = Y_true.shape[1]

        # Auto-generate variable names if not provided
        if var_names is None:
            var_names = [f"Variable {i}" for i in range(n_vars)]

        # Convert physics_predictions into a lookup table
        physics_lookup = {}
        if physics_predictions is not None:
            for entry in physics_predictions:
                idx = entry["index"]
                physics_lookup[idx] = {
                    "values": entry["values"],
                    "label": entry.get("label", f"Physics {idx}")
                }

        # Loop through all variables
        for i in range(n_vars):
            plt.figure(figsize=(8, 4))

            # NN prediction
            plt.scatter(Y_true[:, i], Y_pred[:, i],
                        color=(0.8, 0.475, 0.655), label="NN")

            # Physics predictions (if any exist for this variable)
            if i in physics_lookup:
                phys = physics_lookup[i]
                plt.scatter(Y_true[:, i], phys["values"],
                            color=(0.96, 0.78, 0.06),
                            label=phys["label"])

            # y = x reference line
            plt.plot(Y_true[:, i], Y_true[:, i],
                    color=(0.0, 0.45, 0.70), linestyle='--')

            plt.xlabel("True Values")
            plt.ylabel("Predicted Values")
            plt.title(var_names[i])
            plt.legend()
            plt.tight_layout()

            # Save if needed
            if result_path is not None:
                fname = f"{var_names[i].replace(' ', '_').lower()}_{type}_fit.png"
                spath = os.path.join(result_path, fname)
                plt.savefig(spath)

            plt.show()

    def plot_residuals(self, Y_pred, Y_true, percentage=True,
                    result_path=None, type=None,
                    var_names=None, physics_predictions=None):
        """
        Generic residual plotting function.
        Assumes all inputs are already denormalised.

        Parameters
        ----------
        Y_pred : array (N, M)
            Model predictions (denormalised).
        Y_true : array (N, M)
            Ground truth values (denormalised).
        percentage : bool
            If True, plot percentage error. Otherwise absolute residuals.
        result_path : str or None
            Folder to save plots.
        type : str or None
            Tag for filenames.
        var_names : list of str or None
            Names for each output variable.
        physics_predictions : list of dicts or None
            Each dict must contain:
                - "index": int (variable index)
                - "values": array (N, 1) physics prediction
                - "label": str (optional legend label)
        """

        n_vars = Y_true.shape[1]

        # Auto-generate variable names if not provided
        if var_names is None:
            var_names = [f"Variable {i}" for i in range(n_vars)]

        # Build lookup table for physics predictions
        physics_lookup = {}
        if physics_predictions is not None:
            for entry in physics_predictions:
                idx = entry["index"]
                physics_lookup[idx] = {
                    "values": entry["values"],
                    "label": entry.get("label", f"Physics {idx}")
                }

        # Loop through all variables
        for i in range(n_vars):

            # Compute NN residuals
            residuals = Y_true[:, i] - Y_pred[:, i]
            if percentage:
                nn_error = (residuals / Y_true[:, i]) * 100

            plt.figure(figsize=(4, 4))

            # Plot NN histogram
            if percentage:
                plt.hist(nn_error, bins=30, alpha=0.5,
                        color=(0.835, 0.369, 0.0),
                        edgecolor='black', label="NN")
                plt.xlabel("Percentage Error (%)")
            else:
                plt.hist(residuals, bins=30,
                        color=(0.835, 0.369, 0.0),
                        edgecolor='black')
                plt.xlabel("Error")

            # Plot physics predictions if available
            if i in physics_lookup:
                phys = physics_lookup[i]
                phys_res = Y_true[:, i] - phys["values"]
                if percentage:
                    phys_err = (phys_res / Y_true[:, i]) * 100
                    plt.hist(phys_err, bins=30, alpha=0.5,
                            color=(0.96, 0.780, 0.063),
                            edgecolor='black', label=phys["label"])
                else:
                    plt.hist(phys_res, bins=30, alpha=0.5,
                            color=(0.96, 0.780, 0.063),
                            edgecolor='black', label=phys["label"])

            plt.ylabel("Frequency")
            plt.title(var_names[i])
            plt.legend()
            plt.tight_layout()

            # Save if needed
            if result_path is not None:
                fname = f"{var_names[i].replace(' ', '_').lower()}_{type}_res.png"
                spath = os.path.join(result_path, fname)
                plt.savefig(spath)

            plt.show()

    def plot_residuals_vs_true(self, Y_pred, Y_true, percentage=True,
                    result_path=None, type=None,
                    var_names=None, physics_predictions=None):
        """
        Plots residuals (or percentage error) against true values.
        Assumes all inputs are already denormalised.

        Parameters
        ----------
        Y_pred : array (N, M)
        Y_true : array (N, M)
        percentage : bool
            If True, plot percentage error. Otherwise absolute residuals.
        result_path : str or None
        type : str or None
        var_names : list of str or None
        physics_predictions : list of dicts or None
            Each dict: "index" (int), "values" (array), "label" (str, optional)
        """

        n_vars = Y_true.shape[1]

        if var_names is None:
            var_names = [f"Variable {i}" for i in range(n_vars)]

        physics_lookup = {}
        if physics_predictions is not None:
            for entry in physics_predictions:
                idx = entry["index"]
                physics_lookup[idx] = {
                    "values": entry["values"],
                    "label": entry.get("label", f"Physics {idx}")
                }

        for i in range(n_vars):
            residuals = Y_true[:, i] - Y_pred[:, i]
            if percentage:
                nn_error = (residuals / Y_true[:, i]) * 100
            else:
                nn_error = residuals

            plt.figure(figsize=(6, 4))

            # plt.scatter(Y_true[:, i], nn_error,
            #             color=(0.835, 0.369, 0.0), alpha=0.6,
            #             label="NN", s=10)
            sort_idx = np.argsort(Y_true[:, i])
            plt.plot(Y_true[:, i][sort_idx], nn_error[sort_idx],
                     color=(0.835, 0.369, 0.0), alpha=0.8, label="NN")

            if i in physics_lookup:
                phys = physics_lookup[i]
                phys_res = Y_true[:, i] - phys["values"]
                if percentage:
                    phys_err = (phys_res / Y_true[:, i]) * 100
                else:
                    phys_err = phys_res

                # plt.scatter(Y_true[:, i], phys_err,
                #             color=(0.96, 0.780, 0.063), alpha=0.6,
                #             label=phys["label"], s=10) 
                plt.plot(Y_true[:, i][sort_idx], phys_err[sort_idx],
                         color=(0.96, 0.780, 0.063), alpha=0.8,
                         label=phys["label"])

            plt.axhline(0, color=(0.0, 0.45, 0.70), linestyle='--', linewidth=1)
            plt.xlabel("True Value")
            plt.ylabel("Percentage Error (%)" if percentage else "Residual")
            plt.title(var_names[i])
            plt.legend()
            plt.tight_layout()

            if result_path is not None:
                fname = f"{var_names[i].replace(' ', '_').lower()}_{type}_res_vs_true.png"
                spath = os.path.join(result_path, fname)
                plt.savefig(spath)

            plt.show()

    def plot_prediction(self, Y_pred, Y_true, result_path=None, type=None,
                var_names=None, physics_predictions=None, ymin_zero=False, sort_by=None):
        """
        Generic plotting function for true vs predicted values.
        Assumes all inputs are already denormalised.

        Parameters
        ----------
        Y_pred : array (N, M)
            Model predictions (denormalised).
        Y_true : array (N, M)
            Ground truth values (denormalised).
        result_path : str or None
            Folder to save plots.
        type : str or None
            Tag for filenames.
        var_names : list of str or None
            Names for each output variable.
        physics_predictions : list of dicts or None
            Each dict must contain:
                - "index": int (variable index)
                - "values": array (N, 1) physics prediction
                - "label": str (optional legend label)
        sort_by : bool or None
            If True, sort each variable's plot by that variable's own true values
            when type is 'train' or 'val'.
        """

        n_vars = Y_true.shape[1]

        # Auto-generate variable names if not provided
        if var_names is None:
            var_names = [f"Variable {i}" for i in range(n_vars)]

        do_sort = sort_by is True #and type in ("train", "val")

        # Convert physics_predictions into a lookup table
        physics_lookup = {}
        if physics_predictions is not None:
            for entry in physics_predictions:
                idx = entry["index"]
                physics_lookup[idx] = {
                    "values": np.asarray(entry["values"]).reshape(-1),
                    "label": entry.get("label", f"Physics {idx}")
                }

        # Loop through all variables
        for i in range(n_vars):
            plt.figure(figsize=(8, 4))

            # Sort by this variable's true values if requested
            if do_sort:
                sort_idx = np.argsort(Y_true[:, i])
                true_plot = Y_true[sort_idx, i]
                pred_plot = Y_pred[sort_idx, i]
                phys_plot = physics_lookup[i]["values"][sort_idx] if i in physics_lookup else None
            else:
                true_plot = Y_true[:, i]
                pred_plot = Y_pred[:, i]
                phys_plot = physics_lookup[i]["values"] if i in physics_lookup else None

            x_axis = range(len(true_plot))

            # True values
            plt.plot(x_axis, true_plot,
                        color=(0.0, 0.45, 0.70), label="True")

            # NN prediction
            plt.plot(x_axis, pred_plot,
                        color=(0.8, 0.475, 0.655), label="NN Prediction")

            # Physics predictions (if any exist for this variable)
            if phys_plot is not None:
                plt.plot(x_axis, phys_plot,
                            color=(0.96, 0.78, 0.06),
                            label=physics_lookup[i]["label"])

            x_label = f"Sample (sorted by {var_names[i]})" if do_sort else "Time"
            plt.xlabel(x_label)
            plt.ylabel("Value")
            plt.title(var_names[i])
            plt.legend()
            if ymin_zero:
                plt.ylim(bottom=0)
            plt.tight_layout()

            # Save if needed
            if result_path is not None:
                fname = f"{var_names[i].replace(' ', '_').lower()}_{type}_prediction.png"
                spath = os.path.join(result_path, fname)
                plt.savefig(spath)

            plt.show()