
import tensorflow as tf
from pathlib import Path

# Configuration
DATASET_PATH = Path("dataset")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42

TRAIN_PATH = DATASET_PATH / "Training"
TEST_PATH = DATASET_PATH / "Testing"


def check_dataset():
    """Check the number of images in each class."""

    classes = ["glioma", "meningioma", "notumor", "pituitary"]

    for folder in [TRAIN_PATH, TEST_PATH]:

        print(f"\nDataset: {folder}")

        for class_name in classes:

            class_path = folder / class_name

            if not class_path.exists():
                raise FileNotFoundError(
                    f"Missing folder: {class_path}"
                )

            image_count = sum(
                1 for file in class_path.iterdir()
                if file.is_file()
            )

            print(f"{class_name}: {image_count} images")


def load_datasets():
    """Load training, validation and testing datasets."""

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_PATH,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_PATH,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_PATH,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        label_mode="int"
    )

    class_names = train_ds.class_names

    # Optimize data loading
    train_ds = train_ds.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )

    val_ds = val_ds.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )

    test_ds = test_ds.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )

    return train_ds, val_ds, test_ds, class_names


if __name__ == "__main__":

    print("Checking dataset...")
    check_dataset()

    print("\nLoading MRI datasets...")

    train_ds, val_ds, test_ds, classes = load_datasets()

    print("\nClasses:", classes)

    for images, labels in train_ds.take(1):

        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)

    print("\nPreprocessing completed successfully!")
