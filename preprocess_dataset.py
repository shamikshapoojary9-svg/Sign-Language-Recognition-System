
import os
import numpy as np

DATASET_PATH = "dataset/processed"
OUTPUT_PATH = "dataset/final"

os.makedirs(OUTPUT_PATH, exist_ok=True)

data = []
labels = []

for word in os.listdir(DATASET_PATH):

    word_path = os.path.join(DATASET_PATH, word)

    if not os.path.isdir(word_path) or word.startswith("."):
        continue

    print("Processing word:", word)

    for filename in os.listdir(word_path):

        if not filename.endswith(".npy"):
            continue

        file_path = os.path.join(word_path, filename)

        try:
            sample = np.load(file_path, allow_pickle=False)

            if not np.issubdtype(sample.dtype, np.number):
                continue

            data.append(sample)
            labels.append(word)

        except Exception as e:
            print("Error:", file_path, e)

if not data:
    raise ValueError("No valid NPY files found!")

shapes = set(sample.shape for sample in data)

if len(shapes) != 1:
    raise ValueError(
        f"Different sample shapes found: {shapes}"
    )

X = np.stack(data)
y = np.array(labels)

np.savez_compressed(
    os.path.join(OUTPUT_PATH, "isl_dataset.npz"),
    X=X,
    y=y
)

print("\nPreprocessing completed!")
print("Total samples:", len(X))
print("Total words:", len(set(y)))
print("Dataset shape:", X.shape)
print("Saved successfully!")

