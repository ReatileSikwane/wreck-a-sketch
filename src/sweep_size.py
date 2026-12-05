import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import src.preprocess as pp
from src.model import SketchCNN

ARTIFACTS_DIR = Path("artifacts")
DRAWINGS_DIR = Path("test_drawings")
SIZES = [22, 24, 26, 28]


def main():
    labels = json.loads((ARTIFACTS_DIR / "labels.json").read_text())
    model = SketchCNN(num_classes=len(labels))
    model.load_state_dict(torch.load(ARTIFACTS_DIR / "wreck_a_sketch.pt", map_location="cpu", weights_only=True))
    model.eval()

    files = [
        p for p in sorted(DRAWINGS_DIR.iterdir())
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and p.stem.split("_")[0] in labels
    ]
    print(f"{'probability of the correct class':32s}" + "".join(f"{s:>7d}" for s in SIZES))
    totals = np.zeros(len(SIZES))
    for f in files:
        expected = labels.index(f.stem.split("_")[0])
        image = np.array(Image.open(f).convert("RGBA"))
        row = []
        for size in SIZES:
            pp.TARGET_SIZE = size  # preprocess reads this module-level value on every call
            _, tensor = pp.preprocess(image)
            with torch.no_grad():
                row.append(torch.softmax(model(tensor), dim=1)[0, expected].item())
        totals += row
        print(f"{f.name:32s}" + "".join(f"{p:7.0%}" for p in row))
    print(f"{'mean':32s}" + "".join(f"{t / len(files):7.0%}" for t in totals))


if __name__ == "__main__":
    main()