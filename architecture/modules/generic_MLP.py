import tensorflow as tf
import config_newer as config


class WideMLP(tf.keras.layers.Layer):
    """
    Generic fully-connected neural network.

    Parameters
    ----------
    output_dim : int
        Number of outputs
    hidden_layers : list[int]
        Width of every hidden layer
    activation : str
        Activation function
    dropout_rate : float
        Dropout rate
    l2 : float
        L2 regularization strength.
    """

    def __init__(
        self,
        output_dim,
        hidden_layers,
        activation='relu',
        dropout_rate=0.0,
        l2=0.0,
        name="WideMLP",
    ):
        super().__init__(name=name)

        self.hidden = []

        regularizer = (
            tf.keras.regularizers.l2(l2)
            if l2 > 0
            else None
        )
        initializer = tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=config.SEED)

        for i, units in enumerate(hidden_layers):

            self.hidden.append(

                tf.keras.layers.Dense(
                    units,
                    activation=activation,
                    kernel_regularizer=regularizer,
                    kernel_initializer=initializer,
                    name=f"{name}_dense_{i+1}",
                )

            )

            if dropout_rate > 0:

                self.hidden.append(

                    tf.keras.layers.Dropout(
                        dropout_rate,
                        seed=config.SEED,
                        name=f"{name}_dropout_{i+1}",
                    )

                )

        self.output_layer = tf.keras.layers.Dense(
            output_dim,
            activation=None,
            kernel_initializer=initializer,
            name=f"{name}_output",
        )

    def call(self, inputs, training=False):

        x = inputs

        for layer in self.hidden:
            x = layer(x, training=training)

        return self.output_layer(x)