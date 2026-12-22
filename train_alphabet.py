
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path
import numpy as np

# -----------------------------
# SETTINGS
# -----------------------------

TRAIN_DIR = "Dataset/Training"
VAL_DIR = "Dataset/Validation"
TEST_DIR = "Dataset/Testing"

IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 15

# Limit CPU usage
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

# -----------------------------
# LOAD DATASET
# -----------------------------

print("Loading alphabet dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
    class_names=train_ds.class_names
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
    class_names=train_ds.class_names
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("Classes:", class_names)
print("Number of classes:", num_classes)

# -----------------------------
# DATA PIPELINE
# -----------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# -----------------------------
# CNN MODEL
# -----------------------------

model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),

    layers.Rescaling(1.0 / 255),

    layers.RandomRotation(0.05),
    layers.RandomZoom(0.05),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),

    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# SAVE MODEL CHECKPOINTS
# -----------------------------

Path("models").mkdir(exist_ok=True)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/alphabet_best.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        verbose=1
    )
]

# -----------------------------
# TRAIN
# -----------------------------

print("\nStarting alphabet training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# -----------------------------
# TEST
# -----------------------------

print("\nEvaluating on testing dataset...")

best_model = tf.keras.models.load_model(
    "models/alphabet_best.keras"
)

test_loss, test_accuracy = best_model.evaluate(test_ds)

print("\nFinal Test Accuracy:", round(test_accuracy * 100, 2), "%")

# Save class names
np.save("models/alphabet_classes.npy", np.array(class_names))

print("\nAlphabet model saved successfully!")
print("Model: models/alphabet_best.keras")
print("Labels: models/alphabet_classes.npy")
