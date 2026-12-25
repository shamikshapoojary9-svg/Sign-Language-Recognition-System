from pathlib import Path

import numpy as np
import tensorflow as tf

IMG_SIZE = (128, 128)
BATCH_SIZE = 8
MODEL_DIR = Path("models/mobilenet_alphabet")
CHECKPOINT = MODEL_DIR / "epoch_003.weights.h5"

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

if not CHECKPOINT.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

classes = np.load(MODEL_DIR / "classes.npy").tolist()

test = tf.keras.utils.image_dataset_from_directory(
    "Dataset/Testing",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    class_names=classes,
    shuffle=False,
)

base = tf.keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights=None,
    pooling="avg",
)
base.trainable = False

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(*IMG_SIZE, 3)),
    tf.keras.layers.Rescaling(1 / 127.5, offset=-1),
    base,
    tf.keras.layers.Dense(len(classes), activation="softmax"),
])

model.load_weights(str(CHECKPOINT))
print("Loaded:", CHECKPOINT)

correct = 0
total = 0

for images, labels in test:
    probabilities = model(images, training=False)
    predictions = tf.argmax(probabilities, axis=1, output_type=labels.dtype)
    correct += int(tf.reduce_sum(tf.cast(predictions == labels, tf.int32)))
    total += int(tf.size(labels))

print(f"Correct predictions: {correct}/{total}")
print(f"Test accuracy: {100 * correct / total:.2f}%")