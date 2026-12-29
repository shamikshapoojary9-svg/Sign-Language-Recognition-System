import os
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

DATA_PATH = "Dataset/final/isl_landmarks.npz"
MODEL_DIR = "word_model"

MODEL_PATH = os.path.join(
    MODEL_DIR, "signify_landmark_model.keras"
)
LABEL_PATH = os.path.join(
    MODEL_DIR, "landmark_labels.npy"
)

EPOCHS = 30
BATCH_SIZE = 16

print("Loading landmark dataset...", flush=True)

data = np.load(DATA_PATH)
X = data["X"]
labels = data["y"]

classes, y = np.unique(labels, return_inverse=True)

np.save(LABEL_PATH, classes)

print("Videos:", len(X))
print("Classes:", len(classes))
print("Input shape:", X.shape)

# Split data class by class
rng = np.random.default_rng(42)
train_ids = []
val_ids = []

for class_id in range(len(classes)):
    ids = np.where(y == class_id)[0]
    rng.shuffle(ids)

    if len(ids) == 1:
        train_ids.extend(ids)
        continue

    val_count = max(1, int(len(ids) * 0.2))
    val_ids.extend(ids[:val_count])
    train_ids.extend(ids[val_count:])

train_ids = np.array(train_ids)
val_ids = np.array(val_ids)

rng.shuffle(train_ids)
rng.shuffle(val_ids)

print("Training videos:", len(train_ids))
print("Validation videos:", len(val_ids))

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y[train_ids]),
    y=y[train_ids]
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(
        np.unique(y[train_ids]), weights
    )
}

def make_dataset(indices, training=False):
    dataset = tf.data.Dataset.from_tensor_slices(
        (X[indices], y[indices].astype(np.int32))
    )

    if training:
        dataset = dataset.shuffle(
            len(indices),
            reshuffle_each_iteration=True
        )

    dataset = dataset.batch(BATCH_SIZE)

    if training:
        dataset = dataset.repeat()

    return dataset.prefetch(1)

train_data = make_dataset(train_ids, True)
val_data = make_dataset(val_ids)

# Landmark sequence model
inputs = tf.keras.Input(shape=(30, 126))

x = tf.keras.layers.Masking(mask_value=0.0)(inputs)
x = tf.keras.layers.LSTM(64, return_sequences=True)(x)
x = tf.keras.layers.Dropout(0.3)(x)
x = tf.keras.layers.LSTM(64)(x)
x = tf.keras.layers.Dropout(0.4)(x)
x = tf.keras.layers.Dense(64, activation="relu")(x)

outputs = tf.keras.layers.Dense(
    len(classes),
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

os.makedirs(MODEL_DIR, exist_ok=True)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_loss",
        save_best_only=True
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True
    )
]

print("Starting landmark model training...", flush=True)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    steps_per_epoch=(
        len(train_ids) + BATCH_SIZE - 1
    ) // BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

model.save(MODEL_PATH)

print("\nLANDMARK MODEL TRAINING COMPLETE!")
print("Model:", MODEL_PATH)
print("Labels:", LABEL_PATH)