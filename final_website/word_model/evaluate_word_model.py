import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = "Dataset/final/isl_landmarks.npz"
MODEL_PATH = "word_model/signify_landmark_model.keras"

print("Loading landmark dataset...", flush=True)

data = np.load(DATA_PATH)
X = data["X"]
labels = data["y"]

classes, y = np.unique(labels, return_inverse=True)

# Recreate the same validation split used during training
rng = np.random.default_rng(42)
val_ids = []

for class_id in range(len(classes)):
    ids = np.where(y == class_id)[0]
    rng.shuffle(ids)

    if len(ids) > 1:
        val_count = max(1, int(len(ids) * 0.2))
        val_ids.extend(ids[:val_count])

val_ids = np.array(val_ids)

print("Validation videos:", len(val_ids))
print("Loading landmark model...", flush=True)

model = tf.keras.models.load_model(MODEL_PATH)

print("Evaluating model...", flush=True)

predictions = model.predict(X[val_ids], verbose=0)
predicted_classes = np.argmax(predictions, axis=1)

accuracy = accuracy_score(
    y[val_ids],
    predicted_classes
)

print("\nLANDMARK MODEL VALIDATION ACCURACY:")
print(f"{accuracy * 100:.2f}%")

print("\nCLASS-WISE RESULTS:")
print(classification_report(
    y[val_ids],
    predicted_classes,
    labels=np.arange(len(classes)),
    target_names=classes,
    zero_division=0
))