import numpy as np
import matplotlib.pyplot as plt

DATA_PATH = "Dataset/final/isl_dataset.npz"
WORDS = ["father", "water", "hello", "thank_you"]
FRAMES = [0, 7, 14, 21, 29]

print("Loading dataset...", flush=True)
with np.load(DATA_PATH) as data:
    X = data["X"]
    labels = data["y"]

samples = []
for word in WORDS:
    matches = np.flatnonzero(labels == word)
    if len(matches):
        samples.append((word, int(matches[0])))

if not samples:
    raise ValueError("None of the requested labels were found.")

fig, axes = plt.subplots(
    len(samples), len(FRAMES),
    figsize=(13, 3 * len(samples)),
    squeeze=False
)

for row, (word, index) in enumerate(samples):
    print(f"{word}: video {index}")
    for col, frame in enumerate(FRAMES):
        ax = axes[row, col]
        ax.imshow(X[index, frame])
        ax.set_title(f"{word} | Frame {frame}")
        ax.axis("off")

plt.tight_layout()
plt.show()