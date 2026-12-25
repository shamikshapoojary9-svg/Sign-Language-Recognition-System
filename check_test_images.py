from pathlib import Path
import tensorflow as tf

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
bad_files = []

for path in Path("Dataset/Testing").rglob("*"):
    if path.is_file() and path.suffix.lower() in extensions:
        try:
            tf.io.decode_image(
                tf.io.read_file(str(path)),
                channels=3,
                expand_animations=False,
            )
        except (tf.errors.OpError, ValueError):
            bad_files.append(path)
            print("Unreadable:", path)

print(f"\nUnreadable files: {len(bad_files)}")