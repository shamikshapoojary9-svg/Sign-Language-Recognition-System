import os
import cv2
import numpy as np
import mediapipe as mp

DATA_ROOT = "word_dataset_pretrained"
OUTPUT_DIR = os.path.join("Dataset", "final")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "isl_landmarks.npz")

FRAMES = 30
MAX_HANDS = 2
FEATURES_PER_HAND = 21 * 3

os.makedirs(OUTPUT_DIR, exist_ok=True)

mp_hands = mp.solutions.hands

X = []
y = []

video_files = []

for root, dirs, files in os.walk(DATA_ROOT):
    for filename in files:
        if filename.lower().endswith(".mp4"):
            path = os.path.join(root, filename)
            label = os.path.relpath(
                path, DATA_ROOT
            ).split(os.sep)[0]
            video_files.append((path, label))

print("Videos found:", len(video_files), flush=True)

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=MAX_HANDS,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:

    for index, (path, label) in enumerate(video_files):

        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not cap.isOpened() or total <= 0:
            cap.release()
            print("Skipped:", path, flush=True)
            continue

        positions = np.linspace(
            0, total - 1, FRAMES
        ).astype(int)

        sequence = []
        detected_any = False

        for position in positions:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            success, frame = cap.read()

            frame_features = np.zeros(
                MAX_HANDS * FEATURES_PER_HAND,
                dtype=np.float32
            )

            if success:
                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb)

                if results.multi_hand_landmarks:

                    detected_any = True

                    for hand_index, hand_landmarks in enumerate(
                        results.multi_hand_landmarks
                    ):

                        slot = hand_index

                        if results.multi_handedness:
                            hand_label = (
                                results.multi_handedness[hand_index]
                                .classification[0].label
                            )
                            slot = 0 if hand_label == "Left" else 1

                        points = np.array([
                            [lm.x, lm.y, lm.z]
                            for lm in hand_landmarks.landmark
                        ], dtype=np.float32)

                        # Normalize using the wrist as the origin
                        points -= points[0]

                        scale = np.max(
                            np.linalg.norm(points[:, :2], axis=1)
                        )

                        if scale > 0:
                            points /= scale

                        start = slot * FEATURES_PER_HAND
                        end = start + FEATURES_PER_HAND

                        frame_features[start:end] = points.flatten()

            sequence.append(frame_features)

        cap.release()

        if not detected_any:
            print("No hands detected:", path, flush=True)
            continue

        X.append(np.array(sequence, dtype=np.float32))
        y.append(label)

        if (index + 1) % 25 == 0:
            print(
                f"Processed {index + 1}/{len(video_files)}",
                flush=True
            )

if not X:
    raise RuntimeError(
        "No videos with detectable hands were found."
    )

X = np.array(X, dtype=np.float32)
y = np.array(y)

np.savez_compressed(
    OUTPUT_FILE,
    X=X,
    y=y
)

print("\nLANDMARK DATASET COMPLETE")
print("Videos processed:", len(X))
print("Classes:", len(np.unique(y)))
print("Dataset shape:", X.shape)
print("Saved to:", OUTPUT_FILE)