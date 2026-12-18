from shared_functions_original import *

## ----------------------------------------------------------------
## Physics class
## ----------------------------------------------------------------

class PhysicsLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def call(self, inputs):
        comp_freq = inputs[:, 0] 
        P_low = inputs[:, 1]  
        eff_vol   = inputs[:, 2]
        
        m_dot = # physics correlation goes here
        
        return tf.stack([m_dot], axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 1)

class compressor_PINN(compressor_PINN_base):

    CUSTOM_OBJECTS = {"PhysicsLayer": PhysicsLayer}
    MODEL_NAME = os.path.splitext(os.path.basename(__file__))[0]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        ## Initialise layers
        # NN
        for i, nodes in enumerate(self.NN_layers_size):
            self.NN_layers.append(tf.keras.layers.Dense(nodes, 
                                                        use_bias=True, 
                                                        activation=self.activation,
                                                        kernel_regularizer=regularizers.l2(self.l2),
                                                        kernel_initializer=self.initializer)
                                                        )
            
            if i < len(self.NN_layers_size) - 1:
                self.NN_layers.append(tf.keras.layers.Dropout(self.dropout_rate, seed=self.SEED))

        # physic model
        self.physics_layers = []
        for i, nodes in enumerate(self.physics_layers_size):
            self.physics_layers.append(tf.keras.layers.Dense(nodes, 
                                                        use_bias=True, 
                                                        activation=self.activation,
                                                        kernel_regularizer=regularizers.l2(self.l2),
                                                        kernel_initializer=self.initializer)
                                                        )
            
            if i < len(self.physics_layers_size) - 1:
                self.physics_layers.append(tf.keras.layers.Dropout(self.dropout_rate, seed=self.SEED))
        
        self._build_models()
    
    def _build_models(self):
        self.data_net = self.data_model()
        self.physics_net = self.physics_model()
        self.model = self.joint_model(self.data_net, self.physics_net)
    
    
    ## --------------------------------------------------------------
    ## Physics model
    ## --------------------------------------------------------------

    def physics_model(self):

        inputs = keras.Input(shape=(3,))

        x = PhysicsLayer(name='feature_transform')(inputs)

        for layer in self.physics_layers:
            x = layer(x)

        out = layers.Dense(len(self.physics_pairs), activation='linear', kernel_initializer=self.initializer)(x)
        return keras.Model(inputs, out)

    ## --------------------------------------------------------------
    ## Combine models
    ## --------------------------------------------------------------

    def joint_model(self, data_model, physics_model):
        """  
        Combine data and physics models for simultaneous training
        """
        inputs = keras.Input(shape=(7,))
      
        freq_tensor = SliceLayer(self.data_indices["comp_freq"], name="slice_freq")(inputs)

        
        # Chaining models
        m1 = data_model(inputs)
        
        nn_outputs = {
            name: SliceLayer(self.data_indices[name], name=f'slice_{name}')(m1)
            for name in self.nn_names
        }

        # Denormalise for physics layer
        freq_denorm = (freq_tensor * self.x_std[self.data_indices["comp_freq"]]) +  self.x_mean[self.data_indices["comp_freq"]]
        p_low_denorm = (nn_outputs["p_low"] * self.y_std[self.data_indices["p_low"]]) + self.y_mean[self.data_indices["p_low"]]
        eff_vol_denorm = (nn_outputs["vol_eff_calc"] * self.y_std[self.data_indices["vol_eff_calc"]]) + self.y_mean[self.data_indices["vol_eff_calc"]]

        m2_input   = keras.layers.Concatenate()([freq_denorm,
                                                 p_low_denorm,
                                                 eff_vol_denorm
                                                 ])

        m2 = physics_model(m2_input)

        # Renormalised physics output
        physics_outputs = {}
        for i, (data_name, physics_name) in enumerate(self.physics_pairs):
            raw = SliceLayer(i, name=f'slice_{physics_name}')(m2)
            idx = self.data_indices[data_name]
            normalised = (raw - self.y_mean[idx]) / (self.y_std[idx])
            physics_outputs[physics_name] = normalised

        joint_model = keras.Model(inputs=inputs, outputs={**nn_outputs, **physics_outputs})
        return joint_model


