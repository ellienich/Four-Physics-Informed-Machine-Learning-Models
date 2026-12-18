import json
import tensorflow as tf
from tf.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

from initialise_NN import *
import functions as fn

os.makedirs(save_path, exist_ok=True)

# Build model
model = fn.build_model(hyperparameters, input_dim, output_dim)

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=hyperparameters["patience"],
    restore_best_weights=True)

# Train model
history = model.fit(train_dataset,
                    validation_data=val_dataset,
                    epochs=hyperparameters["epochs"],
                    callbacks=[early_stopping],
                    verbose=1)

# Save model
file_path = os.path.join(save_path, "model.keras")
model.save(file_path)
print("Model saved to:", file_path)

# Save hyperparameters
hp_path = os.path.join(save_path, "hyperparameters.json")
with open(hp_path, "w") as f:
    json.dump({**hyperparameters, "X_cols": X_cols, "Y_cols": Y_cols}, f, indent=4)
print("Hyperparameters saved to:", hp_path)

# Plot loss
print("Val loss", history.history['val_loss'][-1])
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss over Epochs')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(save_path, "loss_curve.png"))
plt.show()