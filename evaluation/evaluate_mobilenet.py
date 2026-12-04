
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from preprocessing.preprocessing import load_datasets

# Load test dataset
_, _, test_ds, class_names = load_datasets()

# Load best MobileNetV2 checkpoint
model = tf.keras.models.load_model(
    "results/best_mobilenet.keras"
)

# Get actual labels
y_true = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

# Predict
predictions = model.predict(test_ds)
y_pred = np.argmax(predictions, axis=1)

# Evaluate
test_loss, test_accuracy = model.evaluate(test_ds)

print("\nMobileNetV2 Test Results")
print("------------------------")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

print("\nClassification Report:\n")
print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", xticks_rotation=45)
plt.title("MobileNetV2 Confusion Matrix")
plt.tight_layout()

Path("results").mkdir(exist_ok=True)
plt.savefig("results/mobilenet_confusion_matrix.png", dpi=300)
plt.show()

print("\nConfusion matrix saved successfully!")
