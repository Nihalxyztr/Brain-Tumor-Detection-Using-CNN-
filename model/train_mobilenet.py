
import tensorflow as tf
import json
from pathlib import Path

from preprocessing.preprocessing import load_datasets
from model.mobilenet_model import build_mobilenet_model


# Create results directory
Path("results").mkdir(exist_ok=True)

# Load dataset
train_ds, val_ds, test_ds, class_names = load_datasets()

# Build MobileNetV2
model = build_mobilenet_model()

# Save class names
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
        "results/best_mobilenet.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

# Start training
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=8,
    callbacks=callbacks
)

# Save trained model
model.save("results/mobilenet_model.keras")

print("\nMobileNetV2 training completed!")
print("Model saved successfully!")
