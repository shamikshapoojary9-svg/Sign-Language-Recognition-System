from pathlib import Path
from tkinter import Tk, filedialog

import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = (128, 128)
MODEL_DIR = Path("models/mobilenet_alphabet")

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

root = Tk()
root.withdraw()
path = filedialog.askopenfilename(
    title="Choose an image from Dataset/Testing/A",
    filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")],
)
root.destroy()

if not path:
    raise SystemExit("No image selected.")

print("Selected image:", path)

image = cv2.imread(path)
if image is None:
    raise SystemExit("Could not open the image.")

classes = np.load(MODEL_DIR / "classes.npy").tolist()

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
model.load_weights(str(MODEL_DIR / "epoch_003.weights.h5"))

rgb = cv2.cvtColor(
    cv2.resize(image, IMG_SIZE),
    cv2.COLOR_BGR2RGB,
)
scores = model(rgb[None, ...].astype("float32"), training=False).numpy()[0]
index = int(np.argmax(scores))

print(f"Predicted letter: {classes[index]}")
print(f"Model confidence: {scores[index]:.1%}")