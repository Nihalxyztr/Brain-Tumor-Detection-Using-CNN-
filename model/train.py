
import tensorflow as tf
import json
from pathlib import Path

from preprocessing.preprocessing import load_datasets
from model.model import build_cnn_model

# Create results directory
Path("results").mkdir(exist_ok=True)

# Load datasets
train_ds, val_ds, test_ds, class_names = load_datasets()

print("\nClass names:", class_names)

# Build model
model = build_cnn_model()

model.summary()

# Save class names for later prediction
with open("results/class_names.json", "w") as f:
    json.dump(class_names, f)

# Training callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        "results/best_model.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

# Train model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5,
    callbacks=callbacks
)

# Save final model
model.save("results/brain_tumor_model.keras")

print("\nTraining completed!")
print("Model saved successfully!")
