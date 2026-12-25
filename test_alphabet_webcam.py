from pathlib import Path
from collections import deque
import time

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

IMG_SIZE = (128, 128)
MODEL_DIR = Path("models/mobilenet_alphabet")

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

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

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap.release()
    raise RuntimeError("Camera not detected.")

votes = deque(maxlen=5)
displayed = ""
raw_label = ""
last_prediction = 0.0
model_input = None

try:
    with mp.solutions.hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.8,
        min_tracking_confidence=0.8,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            size = int(min(h, w) * 0.85)
            x, y = (w - size) // 2, (h - size) // 2

            crop = frame[y:y + size, x:x + size].copy()
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            landmarks_list = result.multi_hand_landmarks or []
            hand_count = len(landmarks_list)

            if hand_count == 0:
                votes.clear()
                displayed = ""
                raw_label = ""
                last_prediction = 0.0
                model_input = None
            else:
                now = time.monotonic()
                if now - last_prediction >= 0.2:
                    model_input = cv2.resize(rgb, IMG_SIZE)
                    scores = model(
                        model_input[None, ...].astype("float32"),
                        training=False,
                    ).numpy()[0]

                    index = int(np.argmax(scores))
                    confidence = float(scores[index])
                    guess = classes[index]
                    raw_label = f"Raw: {guess}  {confidence:.0%}"
                    last_prediction = now

                    if confidence < 0.75:
                        votes.clear()
                        displayed = ""
                    else:
                        votes.append(guess)
                        displayed = guess if votes.count(guess) >= 4 else ""

                for landmarks in landmarks_list:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame[y:y + size, x:x + size],
                        landmarks,
                        mp.solutions.hands.HAND_CONNECTIONS,
                    )

            cv2.rectangle(
                frame, (x, y), (x + size, y + size), (0, 255, 0), 2
            )
            status = "No hand" if hand_count == 0 else (
                displayed or "Reading sign..."
            )
            cv2.putText(frame, status, (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(frame, raw_label, (20, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"Hands: {hand_count} | S: save | Q: quit",
                        (20, 95), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

            cv2.imshow("Alphabet webcam test", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("s"), ord("S")) and model_input is not None:
                saved = cv2.imwrite(
                    "webcam_crop.jpg",
                    cv2.cvtColor(model_input, cv2.COLOR_RGB2BGR),
                )
                print("Saved webcam_crop.jpg" if saved else "Could not save image.")

            if key in (ord("q"), ord("Q")):
                break
finally:
    cap.release()
    cv2.destroyAllWindows()