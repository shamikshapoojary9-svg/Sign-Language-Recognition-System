from flask import Flask, Response, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import threading
import time

app = Flask(__name__, static_folder="frontend", static_url_path="")
import logging
logging.getLogger("werkzeug").setLevel(logging.ERROR)
CORS(app)

MODEL_PATH = "word_model/signify_landmark_model.keras"
LABEL_PATH = "word_model/landmark_labels.npy"

MIN_CONFIDENCE = 0.60   # raise for fewer wrong words, lower for more answers
END_GAP = 0.7           # seconds without hands that mark the end of a sign
MAX_SIGN = 6.0          # longest sign, in seconds
MIN_FRAMES = 8          # ignore brief accidental detections
MODEL_HAND_FRAMES = 16  # training videos mostly had about 7-24 frames with hands

print("Loading SIGNIFY model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
labels = np.load(LABEL_PATH, allow_pickle=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def extract_features(results):
    """Same landmark processing as word_model/prepare_dataset.py."""
    features = np.zeros(126, dtype=np.float32)
    for i, hand in enumerate(results.multi_hand_landmarks):
        slot = i
        if results.multi_handedness:
            side = results.multi_handedness[i].classification[0].label
            slot = 0 if side == "Left" else 1
        points = np.array([[p.x, p.y, p.z] for p in hand.landmark], dtype=np.float32)
        points -= points[0]
        scale = np.max(np.linalg.norm(points[:, :2], axis=1))
        if scale > 0:
            points /= scale
        features[slot * 63:slot * 63 + 63] = points.flatten()
    return features


class SignRecognizer:
    """Collects one whole sign, then predicts it once."""

    def __init__(self):
        self.lock = threading.Lock()
        self.result_id = 0
        self.reset()

    def reset(self):
        self.frames = []
        self.started = self.last_seen = 0.0
        self.wait_for_hands_down = False
        self.word = ""
        self.confidence = 0.0
        self.status = "Show a sign"

    def update(self, features, now):
        """features is None when no hand is visible."""
        if features is not None:
            if self.wait_for_hands_down:
                self.last_seen = now
                return
            if not self.frames:
                self.started = now
                self.word, self.confidence = "", 0.0
                self.status = "Signing..."
            self.frames.append(features)
            self.last_seen = now
            if now - self.started >= MAX_SIGN:
                self.classify()
                self.wait_for_hands_down = True
        elif now - self.last_seen >= END_GAP:
            self.wait_for_hands_down = False
            if self.frames:
                self.classify()

    def classify(self):
        frames, self.frames = self.frames, []
        if len(frames) < MIN_FRAMES:
            self.status = "Too short, sign again"
            return

        np.save(f"sign_{int(time.time())}.npy", np.array(frames))

        # Spread the chosen frames evenly over the WHOLE sign, as in training.
        count = min(len(frames), MODEL_HAND_FRAMES)
        picks = np.linspace(0, len(frames) - 1, count).round().astype(int)
        data = np.zeros((1, 30, 126), dtype=np.float32)  # zeros are masked by the model
        data[0, :count] = np.array(frames)[picks]

        scores = np.asarray(model(data, training=False))[0]
        top = np.argsort(scores)[-3:][::-1]
        print("Top predictions:", [(str(labels[i]), round(float(scores[i]), 3)) for i in top], flush=True)

        self.confidence = float(scores[top[0]])
        if self.confidence >= MIN_CONFIDENCE:
            self.word = str(labels[top[0]])
            self.status = "Recognised"
            self.result_id += 1
        else:
            self.status = "Not sure, sign again"

    @property
    def text(self):
        return self.word or self.status


recognizer = SignRecognizer()
camera = None
camera_lock = threading.Lock()
camera_active = False


def generate_frames():
    with mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5) as hands:
        while camera_active:
            with camera_lock:
                success, frame = camera.read() if camera else (False, None)
            if not success:
                break

            # Detect on the UNMIRRORED frame, exactly like the training videos.
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            features = None
            if results.multi_hand_landmarks:
                features = extract_features(results)
                for hand in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            with recognizer.lock:
                recognizer.update(features, time.monotonic())
                text = recognizer.text

            # Mirror only the picture the user sees.
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, "SIGNIFY: " + text, (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            ok, buffer = cv2.imencode(".jpg", frame)
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + buffer.tobytes() + b"\r\n")

@app.route("/")
def home():
    return app.send_static_file("index.html")

@app.route("/start", methods=["POST"])
def start_camera():
    global camera, camera_active
    if not camera_active:
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = None
            return jsonify({"error": "Camera unavailable"}), 500
        with recognizer.lock:
            recognizer.reset()
        camera_active = True
    return jsonify({"status": "Camera started"})


@app.route("/stop", methods=["POST"])
def stop_camera():
    global camera, camera_active
    camera_active = False
    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None
    with recognizer.lock:
        recognizer.reset()
    return jsonify({"status": "Camera stopped"})


@app.route("/video")
def video():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/prediction")
def prediction():
    with recognizer.lock:
        return jsonify({
            "text": recognizer.text,          # same key your page already uses
            "word": recognizer.word,          # empty unless a sign was recognised
            "status": recognizer.status,
            "confidence": recognizer.confidence,
            "id": recognizer.result_id,       # changes once per recognised sign
        })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
