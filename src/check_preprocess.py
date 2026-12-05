import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.model import SketchCNN
from src.preprocess import TARGET_SIZE, preprocess

ARTIFACTS_DIR = Path("artifacts")
DRAWINGS_DIR = Path("test_drawings")


def measure_training_bbox(n=5000):
    data = np.load("data/processed/quickdraw_subset.npz")
    imgs = data["X_val"][:n].reshape(-1, 28, 28) > 40
    sides = []
    for img in imgs:
        ys, xs = np.where(img)
        if len(ys):
            sides.append(max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1))
    p10, p50, p90 = np.percentile(sides, [10, 50, 90])
    print(f"Training drawings, longest side of the ink: p10={p10:.0f}  median={p50:.0f}  p90={p90:.0f} px")
    print(f"Current TARGET_SIZE in preprocess.py: {TARGET_SIZE}\n")


def main():
    measure_training_bbox()

    labels = json.loads((ARTIFACTS_DIR / "labels.json").read_text())
    model = SketchCNN(num_classes=len(labels))
    model.load_state_dict(torch.load(ARTIFACTS_DIR / "wreck_a_sketch.pt", map_location="cpu", weights_only=True))
    model.eval()

    files = sorted(p for p in DRAWINGS_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not files:
        print(f"No images found in {DRAWINGS_DIR}/")
        return

    rows, correct, checked = [], 0, 0
    for f in files:
        original = np.array(Image.open(f).convert("RGBA"))
        result = preprocess(original)
        if result is None:
            print(f"{f.name}: nothing detected")
            continue
        arr28, tensor = result
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]
        top = torch.topk(probs, 3)
        guesses = [(labels[i], p.item()) for p, i in zip(top.values, top.indices)]
        text = ", ".join(f"{name} {p:.0%}" for name, p in guesses)

        expected = f.stem.split("_")[0]
        if expected in labels:
            checked += 1
            hit = guesses[0][0] == expected
            correct += hit
            text += "  [OK]" if hit else f"  [expected {expected}]"
        print(f"{f.name}: {text}")
        rows.append((original, arr28, text))

    if checked:
        print(f"\nTop-1 correct on your drawings: {correct}/{checked}")

    fig, axes = plt.subplots(len(rows), 2, figsize=(6, 2.4 * len(rows)), squeeze=False)
    for r, (original, arr28, text) in enumerate(rows):
        axes[r, 0].imshow(original)
        axes[r, 1].imshow(arr28, cmap="gray", vmin=0, vmax=255)
        axes[r, 1].set_title(text, fontsize=7)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "preprocess_check.png", dpi=120)
    print("Saved artifacts/preprocess_check.png")


if __name__ == "__main__":
    main()