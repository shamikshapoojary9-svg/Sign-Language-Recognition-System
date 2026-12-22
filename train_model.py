
import os
import numpy as np
import tensorflow as tf

# =====================================
# SETTINGS
# =====================================

TOTAL_EPOCHS = 15
BATCH_SIZE = 2

DATA_PATH = "Dataset/final/isl_dataset.npz"
MODEL_DIR = "models"

WEIGHTS_PATH = os.path.join(MODEL_DIR, "isl_checkpoint.npz")
EPOCH_PATH = os.path.join(MODEL_DIR, "last_epoch.txt")
LABEL_PATH = os.path.join(MODEL_DIR, "label_classes.npy")

os.makedirs(MODEL_DIR, exist_ok=True)

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

# =====================================
# LOAD DATA
# =====================================

print("Loading dataset...", flush=True)

data = np.load(DATA_PATH)
X = data["X"]
y_original = data["y"]

classes, y = np.unique(y_original, return_inverse=True)
num_classes = len(classes)

if num_classes != 40:
    raise ValueError(f"Expected 40 words, found {num_classes}")

if len(X) != len(y):
    raise ValueError("Images and labels do not match!")

np.save(LABEL_PATH, classes)

print("Dataset:", X.shape, flush=True)
print("Words:", num_classes, flush=True)

# =====================================
# RESIZE VIDEOS
# =====================================

print("Resizing videos...", flush=True)

X_small = np.empty(
    (len(X), 30, 64, 64, 3),
    dtype=np.uint8
)

for i in range(len(X)):
    resized = tf.image.resize(X[i], (64, 64))
    X_small[i] = resized.numpy().astype(np.uint8)

    if (i + 1) % 50 == 0:
        print(f"Resized {i + 1}/{len(X)}", flush=True)

del X

# =====================================
# TRAIN / VALIDATION SPLIT
# =====================================

print("Preparing data split...", flush=True)

np.random.seed(42)

train_indices = []
val_indices = []

for class_id in range(num_classes):
    indices = np.where(y == class_id)[0]
    np.random.shuffle(indices)

    if len(indices) >= 5:
        split = max(1, int(len(indices) * 0.2))
        val_indices.extend(indices[:split])
        train_indices.extend(indices[split:])
    else:
        train_indices.extend(indices)

train_indices = np.array(train_indices)
val_indices = np.array(val_indices)

X_train = X_small[train_indices]
y_train = y[train_indices]

X_val = X_small[val_indices]
y_val = y[val_indices]

del X_small

print("Training samples:", len(X_train), flush=True)
print("Validation samples:", len(X_val), flush=True)

# =====================================
# CLASS WEIGHTS
# =====================================

counts = np.bincount(y_train, minlength=num_classes)

class_weights = {}

for class_id, count in enumerate(counts):
    if count > 0:
        weight = len(y_train) / (num_classes * count)
        class_weights[class_id] = min(float(weight), 5.0)

print("Class weights prepared.", flush=True)

# =====================================
# BUILD MODEL
# Keep architecture compatible
# with the previous checkpoint.
# =====================================

def build_model():

    inputs = tf.keras.Input(shape=(30, 64, 64, 3))

    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)

    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Conv2D(16, (3, 3), activation="relu")
    )(x)

    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.MaxPooling2D()
    )(x)

    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu")
    )(x)

    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.GlobalAveragePooling2D()
    )(x)

    x = tf.keras.layers.LSTM(32)(x)

    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Dense(32, activation="relu")(x)

    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax"
    )(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

# =====================================
# CHECKPOINT CALLBACK
# =====================================

class EpochCheckpoint(tf.keras.callbacks.Callback):

    def on_epoch_end(self, epoch, logs=None):

        temp_path = WEIGHTS_PATH + ".tmp"

        with open(temp_path, "wb") as f:
            np.savez(f, *self.model.get_weights())

        os.replace(temp_path, WEIGHTS_PATH)

        with open(EPOCH_PATH + ".tmp", "w") as f:
            f.write(str(epoch + 1))

        os.replace(EPOCH_PATH + ".tmp", EPOCH_PATH)

        print(
            f"\nCheckpoint saved after Epoch {epoch + 1}",
            flush=True
        )

# =====================================
# BUILD AND LOAD CHECKPOINT
# =====================================

model = build_model()

if os.path.exists(WEIGHTS_PATH) and os.path.exists(EPOCH_PATH):

    print("Loading previous checkpoint...", flush=True)

    with np.load(WEIGHTS_PATH) as saved:
        weights = [
            saved[key]
            for key in sorted(
                saved.files,
                key=lambda x: int(x.split("_")[1])
            )
        ]

    model.set_weights(weights)

    with open(EPOCH_PATH, "r") as f:
        initial_epoch = int(f.read().strip())

    print("Resuming after epoch:", initial_epoch, flush=True)

else:
    initial_epoch = 0
    print("Starting new model.", flush=True)

# =====================================
# TRAIN
# =====================================

if initial_epoch >= TOTAL_EPOCHS:

    print("Requested epochs already completed.")

else:

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        initial_epoch=initial_epoch,
        epochs=TOTAL_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=[EpochCheckpoint()],
        shuffle=True,
        verbose=1
    )

    print("Training completed!", flush=True)

print("Checkpoint:", WEIGHTS_PATH)
