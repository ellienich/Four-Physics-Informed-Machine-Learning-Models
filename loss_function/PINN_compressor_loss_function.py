from shared_PINN_functions import *

## ----------------------------------------------------------------
## PINN class
## ----------------------------------------------------------------

class compressor_PINN(compressor_PINN_base):

    CUSTOM_OBJECTS = {}
    MODEL_NAME = os.path.splitext(os.path.basename(__file__))[0]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Collocation domain bounds (min/max of X, used to sample collocation points)
        normalization = kwargs.get("normalization", {})
        self.x_min = tf.constant(normalization["x_min"], dtype=tf.float32)
        self.x_max = tf.constant(normalization["x_max"], dtype=tf.float32)
        self.n_collocation = kwargs.get("hyperparameters", {}).get("n_collocation", 1000)
        self.tolerance     = kwargs.get("hyperparameters", {}).get("tolerance", 0.05)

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

        self._build_models()

    def _build_models(self):
        self.data_net = self.data_model()

        self.X_collocation = tf.random.uniform(shape=(self.n_collocation, self.input_dim),
                                                minval=self.x_min,
                                                maxval=self.x_max)

        self.model = self._named_output_model(self.data_net)

    def _named_output_model(self, data_net):
        """Build a model that returns named-output dicts compatible with results code.
        """
        inputs = keras.Input(shape=(self.input_dim,))

        # NN outputs — slice each column by position
        data_out = data_net(inputs)
        nn_outputs = {
            name: SliceLayer(i, name=f'nn_slice_{name}')(data_out)
            for i, name in enumerate(self.nn_names)
        }

        return keras.Model(inputs=inputs, outputs={**nn_outputs})

    ## --------------------------------------------------------------
    ## Physics correlation (used directly in calc_loss, on collocation points)
    ## --------------------------------------------------------------

    def physics_correlation(self, comp_freq, p_low, eff_vol):

        m_dot = # add physics correlation here

        return m_dot

    ## --------------------------------------------------------------
    ## Loss
    ## --------------------------------------------------------------

    def calc_loss(self, X_batch, y_batch):
        # Cast both inputs to float32 to match model weights
        X_batch = tf.cast(X_batch, tf.float32)
        y_batch = tf.cast(y_batch, tf.float32)

        # Data loss
        y_norm = self.data_net(X_batch, training=True)
        mse_loss = self.loss(y_batch, y_norm)

        # Physics loss — evaluated on the fixed collocation set
        y_col_pred = self.data_net(self.X_collocation, training=True)

        xi = self.data_indices
        freq_idx    = xi["comp_freq"]
        p_low_idx   = xi["p_low"]
        eff_vol_idx = xi["vol_eff_calc"]
        mdot_idx    = xi["ref_mass_flow"]

        freq_denorm    = self.X_collocation[:, freq_idx] * self.x_std[freq_idx]    + self.x_mean[freq_idx]
        p_low_denorm   = y_col_pred[:, p_low_idx]         * self.y_std[p_low_idx]   + self.y_mean[p_low_idx]
        eff_vol_denorm = y_col_pred[:, eff_vol_idx]        * self.y_std[eff_vol_idx] + self.y_mean[eff_vol_idx]

        m_dot_phys      = self.physics_correlation(freq_denorm, p_low_denorm, eff_vol_denorm)
        m_dot_phys_norm = (m_dot_phys - self.y_mean[mdot_idx]) / self.y_std[mdot_idx]

        m_dot_pred = y_col_pred[:, mdot_idx]

        tol = self.tolerance * tf.abs(m_dot_phys_norm)      
        error = tf.abs(m_dot_pred - m_dot_phys_norm)
        physics_loss = tf.reduce_mean(tf.square(tf.nn.relu(error - tol)))

        total_loss = (self.physics_weight * physics_loss) + mse_loss

        if self.physics == True:
            return total_loss, mse_loss, physics_loss
        else:
            return mse_loss

