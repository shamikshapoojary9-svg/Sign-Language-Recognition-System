
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
sample_path = Path("Dataset/processed/hello/hello__INCLUDE__00567__MVI_0030.npy")

video = np.load(sample_path)

print("Shape:", video.shape)
print("Data type:", video.dtype)

indices = [0, 5, 10, 15, 20, 25, 29]

fig, axes = plt.subplots(1, len(indices), figsize=(18, 4))

for ax, idx in zip(axes, indices):
    ax.imshow(video[idx])
    ax.set_title(f"Frame {idx}")
    ax.axis("off")

plt.tight_layout()
plt.show()
