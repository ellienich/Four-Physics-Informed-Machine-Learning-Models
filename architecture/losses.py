import tensorflow as tf


class HeatPumpLoss:
    """
    Computes all losses for the modular HeatPump model.

    Returns
    -------
    total_loss : tf.Tensor

    loss_dict : dict
        Individual loss terms for logging.
    """

    def __init__(self, config):

        self.config = config
        self.weights = config.LOSS_WEIGHTS
        self.active = config.ACTIVE_MODULES
        self.t_con_idx = config.T_CON_IDX
        self.t_evap_idx = config.T_EVAP_IDX
        self.mse = tf.keras.losses.MeanSquaredError()
        self.module_outputs = {
            "pressure": config.PRESSURE_NET["outputs"],
            "enthalpy": config.ENTHALPY_NET["outputs"],
            "mdot": config.MDOT_NET["outputs"],
            "power": config.POWER_NET["outputs"]
        }

    #------------------------------------------------------------------
    # Helper
    #------------------------------------------------------------------

    def _mse_keys(self, predictions, targets, keys):
        loss = tf.constant(0.0, dtype=tf.float32)
        n = 0

        for key in keys:
            if key in predictions and key in targets:
                loss += self.mse(targets[key], predictions[key])
                n += 1

        if n > 0:
            loss /= tf.cast(n, tf.float32)

        return loss

    #------------------------------------------------------------------
    # Physics constraints
    #------------------------------------------------------------------
    def _pressure_constraint(self,predictions):
        if "P_diff" not in predictions:
            return 0.0
        return tf.reduce_mean(tf.nn.relu(-predictions["P_diff"]))
        
    
    def _enthalpy_constraint(self, predictions):
        penalty = 0.0

        if "h1" in predictions and "h2" in predictions:
            penalty += tf.reduce_mean(tf.nn.relu(predictions["h1"] - predictions["h2"]))

        if "h2" in predictions and "h3" in predictions:
            penalty += tf.reduce_mean(tf.nn.relu(predictions["h3"] - predictions["h2"]))
        
        return penalty

    def _carnot_cop_constraint(self, predictions, inputs):
        required = ["h2", "h3", "m_dot", "power"]
        if not all(k in predictions for k in required):
            return 0.0

        Q_cond = predictions["m_dot"] * (predictions["h2"] - predictions["h3"])
        cop_pred = Q_cond / (predictions["power"] + 1e-6)

        T_con = tf.gather(inputs, self.t_con_idx, axis=1)
        T_evap = tf.gather(inputs, self.t_evap_idx, axis=1)
        cop_carnot = T_con / (T_con - T_evap + 1e-6)

        return tf.reduce_mean(tf.nn.relu(cop_pred - cop_carnot))


    def physics_loss(self, predictions, inputs):

        penalty = tf.constant(0.0, dtype=tf.float32)

        # P_high > P_low
        if self.config.ACTIVE_CONSTRAINS["pressure"]:
            penalty += self.config.PHYSICS_WEIGHTS["pressure"] * self._pressure_constraint(predictions)

        # h2 > h1 and h2 > h3
        if self.config.ACTIVE_CONSTRAINS["enthalpy"]:
            penalty += self.config.PHYSICS_WEIGHTS["enthalpy"] * self._enthalpy_constraint(predictions)

        if self.config.ACTIVE_CONSTRAINS["carnot_cop"]:
            penalty += self.config.PHYSICS_WEIGHTS["carnot_cop"] * self._carnot_cop_constraint(predictions, inputs)

        return penalty

    #------------------------------------------------------------------
    # Main interface
    #------------------------------------------------------------------

    def __call__(self, predictions, targets, inputs):

        losses = {}
        total = tf.constant(0.0, dtype=tf.float32)

        # Data losses
        for module_name, keys in self.module_outputs.items():
            if not self.active[module_name]:
                continue

            module_loss = self._mse_keys(predictions, targets, keys)
            losses[module_name] = module_loss
            total += (self.weights[module_name] * module_loss)

        # Physics
        physics = self.physics_loss(predictions, inputs)
        losses["physics"] = physics
        total += (self.weights["physics"] * physics)
        
        losses["total"] = total

        return total, losses