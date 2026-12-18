from .generic_MLP import *

class PressureModule(tf.keras.layers.Layer):
    def __init__(self, config):
        super().__init__()

        self.network = WideMLP(
            output_dim =len(config.PRESSURE_NET["outputs"]),
            hidden_layers=config.PRESSURE_NET["hidden_layers"],
            activation=config.ACTIVATION,
            dropout_rate=config.DROPOUT_RATE,
            l2=config.L2,
            name="pressure"
        )

    def call(self, x, training=False):
        return self.network(x, training=training)
    
class EnthalpyModule(tf.keras.layers.Layer):
    def __init__(self, config):
        super().__init__()

        self.network = WideMLP(
            output_dim=len(config.ENTHALPY_NET["outputs"]),
            hidden_layers=config.ENTHALPY_NET["hidden_layers"],
            activation=config.ACTIVATION,
            dropout_rate=config.DROPOUT_RATE,
            l2=config.L2,
            name="enthalpy"
        )

    def call(self, x, training=False):
        return self.network(x, training=training)
    
class MdotModule(tf.keras.layers.Layer):
    def __init__(self, config):
        super().__init__()

        self.network = WideMLP(
            output_dim=len(config.MDOT_NET["outputs"]),
            hidden_layers=config.MDOT_NET["hidden_layers"],
            activation=config.ACTIVATION,
            dropout_rate=config.DROPOUT_RATE,
            l2=config.L2,
            name="mdot"
        )

    def call(self, x, training=False):
        return self.network(x, training=training)
    
class PowerModule(tf.keras.layers.Layer):
    def __init__(self, config):
        super().__init__()

        self.network = WideMLP(
            output_dim=len(config.POWER_NET["outputs"]),
            hidden_layers=config.POWER_NET["hidden_layers"],
            activation=config.ACTIVATION,
            dropout_rate=config.DROPOUT_RATE,
            l2=config.L2,
            name="power"
        )

    def call(self, x, training=False):
        return self.network(x, training=training)
