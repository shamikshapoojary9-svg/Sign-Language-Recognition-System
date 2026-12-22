
import os
import numpy as np
import tensorflow as tf

# =====================================
# SETTINGS
# =====================================

DATA_PATH = "Dataset/final/isl_dataset.npz"
WEIGHTS_PATH = "models/isl_checkpoint.npz"
LABEL_PATH = "models/label_classes.npy"

BATCH_SIZE = 2

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

# =====================================
# CHECK FILES
# =====================================

for path in [DATA_PATH, WEIGHTS_PATH, LABEL_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

# =====================================
# LOAD DATASET
# =====================================

print("Loading dataset...", flush=True)

data = np.load(DATA_PATH)
X = data["X"]
y_original = data["y"]

classes, y = np.unique(y_original, return_inverse=True)
num_classes = len(classes)

saved_classes = np.load(LABEL_PATH)

if not np.array_equal(classes, saved_classes):
    raise ValueError("Saved labels do not match dataset labels!")

print("Total videos:", len(X))
print("Total words:", num_classes)

# =====================================
# RESIZE VIDEOS
# =====================================

print("\nResizing videos...", flush=True)

X_small = np.empty(
    (len(X), 30, 64, 64, 3),
    dtype=np.uint8
)

for i in range(len(X)):
    resized = tf.image.resize(X[i], (64, 64))
    X_small[i] = resized.numpy().astype(np.uint8)

    if (i + 1) % 50 == 0:
        print(f"Resized {i + 1}/{len(X)}")

del X

# =====================================
# SAME VALIDATION SPLIT
# =====================================

print("\nPreparing validation data...", flush=True)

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

val_indices = np.array(val_indices)

X_val = X_small[val_indices]
y_val = y[val_indices]

del X_small

print("Validation samples:", len(X_val))

# =====================================
# BUILD SAME MODEL
# =====================================

def build_model():

    inputs = tf.keras.Input(shape=(30, 64, 64, 3))

    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)

    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Conv2D(
            16, (3, 3), activation="relu"
        )
    )(x)

    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.MaxPooling2D()
    )(x)

    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Conv2D(
            32, (3, 3), activation="relu"
        )
    )(x)

    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.GlobalAveragePooling2D()
    )(x)

    x = tf.keras.layers.LSTM(32)(x)

    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Dense(
        32, activation="relu"
    )(x)

    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax"
    )(x)

    return tf.keras.Model(inputs, outputs)


model = build_model()

# =====================================
# LOAD TRAINED CHECKPOINT
# =====================================

print("\nLoading trained model...", flush=True)

with np.load(WEIGHTS_PATH) as saved:

    weights = [
        saved[key]
        for key in sorted(
            saved.files,
            key=lambda x: int(x.split("_")[1])
        )
    ]

model.set_weights(weights)

print("Model loaded successfully!")

# =====================================
# MAKE PREDICTIONS
# =====================================

print("\nTesting predictions...", flush=True)

predictions = model.predict(
    X_val,
    batch_size=BATCH_SIZE,
    verbose=1
)

predicted_ids = np.argmax(predictions, axis=1)

# =====================================
# CALCULATE ACCURACY
# =====================================

correct = np.sum(predicted_ids == y_val)
total = len(y_val)

accuracy = (correct / total) * 100 if total else 0

print("\n=================================")
print("       MODEL TEST RESULTS")
print("=================================")

print("Total validation videos:", total)
print("Correct predictions:", correct)
print("Incorrect predictions:", total - correct)
print(f"Validation accuracy: {accuracy:.2f}%")

# =====================================
# DISPLAY PREDICTIONS
# =====================================

print("\nINDIVIDUAL PREDICTIONS")
print("---------------------------------")

for i in range(total):

    actual_word = classes[y_val[i]]
    predicted_word = classes[predicted_ids[i]]

    confidence = predictions[i][predicted_ids[i]] * 100

    status = "CORRECT" if predicted_ids[i] == y_val[i] else "WRONG"

    print(
        f"{i + 1}. Actual: {actual_word} | "
        f"Predicted: {predicted_word} | "
        f"Confidence: {confidence:.2f}% | {status}"
    )

# =====================================
# PER-WORD RESULTS
# =====================================

print("\nPER-WORD ACCURACY")
print("---------------------------------")

for class_id in range(num_classes):

    mask = y_val == class_id
    count = np.sum(mask)

    if count == 0:
        continue

    class_correct = np.sum(
        predicted_ids[mask] == y_val[mask]
    )

    class_accuracy = (class_correct / count) * 100

    print(
        f"{classes[class_id]}: "
        f"{class_correct}/{count} "
        f"({class_accuracy:.2f}%)"
    )

print("\nTesting completed!")
