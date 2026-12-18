import tensorflow as tf

from modules.class_modules import PressureModule, EnthalpyModule, MdotModule, PowerModule

class HeatPump(tf.keras.Model):
    """Modular Heat Pump Network"""

    def __init__(self, config):
        super().__init__()

        self.config = config

        active = self.config.ACTIVE_MODULES

        self.use_pressure = active["pressure"]
        self.use_enthalpy = active["enthalpy"]
        self.use_mdot = active["mdot"]
        self.use_power = active["power"]

        if self.use_pressure:
            self.pressure = PressureModule(config)
        
        if self.use_enthalpy:
            self.enthalpy = EnthalpyModule(config)

        if self.use_mdot:
            self.mdot = MdotModule(config)

        if self.use_power:
            self.power = PowerModule(config)

        self.pressure_keys = config.PRESSURE_NET["outputs"]
        self.enthalpy_keys = config.ENTHALPY_NET["outputs"]
        self.mdot_keys = config.MDOT_NET["outputs"]
        self.power_keys = config.POWER_NET["outputs"]

    @staticmethod
    def _concat_inputs(*tensors):
        """Concatenate all tensors"""

        tensors = [t for t in tensors if t is not None]
        return tf.concat(tensors, axis=1)
    
    def _add_outputs(self, outputs, tensor, keys):
        """
        Split a multi-output tensor into named outputs.
        """
        if tensor is None:
            return

        for i, key in enumerate(keys):
            outputs[key] = tensor[:, i:i+1]
    
    def call(self, x, training=False):
        """Forward pass"""

        pressure = None
        enthalpy = None
        mdot = None
        power = None

        outputs = {}
        current_inputs = x

        if self.use_pressure:
            pressure = self.pressure(current_inputs, training=training)
            self._add_outputs(outputs, pressure, self.pressure_keys)
            current_inputs = self._concat_inputs(current_inputs, pressure)

        if self.use_enthalpy:
            enthalpy = self.enthalpy(current_inputs, training=training)
            self._add_outputs(outputs, enthalpy, self.enthalpy_keys)
            current_inputs = self._concat_inputs(current_inputs, enthalpy)
        
        if self.use_mdot:
            mdot = self.mdot(current_inputs, training=training)
            self._add_outputs(outputs, mdot, self.mdot_keys)
            current_inputs = self._concat_inputs(current_inputs, mdot)

        if self.use_power:
            power = self.power(current_inputs, training=training)
            self._add_outputs(outputs, power, self.power_keys)

        return outputs