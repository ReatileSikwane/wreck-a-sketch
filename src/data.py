import argparse
import json
import socket
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

CATEGORIES = [
    "airplane", "apple", "bicycle", "car", "cat", "clock", "cup",
    "door", "envelope", "eye", "fish", "flower", "house", "moon",
    "mountain", "pizza", "star", "sun", "tree", "umbrella",
]
BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"
RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts")


def download_class(name: str) -> Path:
    dest = RAW_DIR / f"{name}.npy"
    if dest.exists():
        return dest
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"Downloading {name}...")
    urllib.request.urlretrieve(f"{BASE_URL}/{quote(name)}.npy", tmp)
    tmp.rename(dest)  # only appears under its final name once complete
    return dest

def download_class(name: str, retries: int = 5) -> Path:
    dest = RAW_DIR / f"{name}.npy"
    if dest.exists():
        return dest
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    socket.setdefaulttimeout(60)  # fail instead of hanging forever on a dead connection
    for attempt in range(1, retries + 1):
        try:
            print(f"Downloading {name} (attempt {attempt}/{retries})...")
            urllib.request.urlretrieve(f"{BASE_URL}/{quote(name)}.npy", tmp)
            tmp.rename(dest)  # only appears under its final name once complete
            return dest
        except OSError as e:
            print(f"  failed: {e}")
            if attempt == retries:
                raise
            time.sleep(5 * attempt)


def build_subset(samples_per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for label, name in enumerate(CATEGORIES):
        arr = np.load(RAW_DIR / f"{name}.npy", mmap_mode="r")
        n = min(samples_per_class, len(arr))
        idx = np.sort(rng.choice(len(arr), size=n, replace=False))
        xs.append(np.asarray(arr[idx]))
        ys.append(np.full(n, label, dtype=np.int64))
        print(f"{name}: kept {n} of {len(arr)}")
    return np.concatenate(xs), np.concatenate(ys)


def save_sample_grid(X, y, per_class: int = 8):
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    imgs = X.reshape(-1, 28, 28)
    fig, axes = plt.subplots(len(CATEGORIES), per_class, figsize=(per_class, len(CATEGORIES)))
    for row, name in enumerate(CATEGORIES):
        class_imgs = imgs[y == row][:per_class]
        for col in range(per_class):
            ax = axes[row, col]
            ax.imshow(class_imgs[col], cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "sample_grid.png", dpi=120)
    print("Saved artifacts/sample_grid.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-class", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for name in CATEGORIES:
        download_class(name)

    X, y = build_subset(args.samples_per_class, args.seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=args.seed
    )

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PROC_DIR / "quickdraw_subset.npz",
        X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
    )
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    (ARTIFACTS_DIR / "labels.json").write_text(json.dumps(CATEGORIES, indent=2))

    print(f"X_train {X_train.shape} {X_train.dtype}, X_val {X_val.shape}")
    print(f"pixel range: {X_train.min()} to {X_train.max()}")
    print(f"train per class (min/max): {np.bincount(y_train).min()} / {np.bincount(y_train).max()}")
    save_sample_grid(X_train, y_train)


if __name__ == "__main__":
    main()