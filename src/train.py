import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import SketchCNN, count_parameters

DATA_PATH = Path("data/processed/quickdraw_subset.npz")
ARTIFACTS_DIR = Path("artifacts")


def load_data():
    d = np.load(DATA_PATH)

    def prep(x):
        # (N, 784) uint8 -> (N, 1, 28, 28) float32 in [0, 1]
        return torch.from_numpy(x).float().div_(255.0).reshape(-1, 1, 28, 28)

    return (
        prep(d["X_train"]), torch.from_numpy(d["y_train"]),
        prep(d["X_val"]), torch.from_numpy(d["y_val"]),
    )


def augment(x, max_rot=15.0, scale_range=(0.8, 1.2), max_shift=0.12, thicken_prob=0.3):
    """Random rotation, scale, shift and stroke thickening for a whole batch."""
    n = x.size(0)
    angle = (torch.rand(n) * 2 - 1) * math.radians(max_rot)
    scale = torch.empty(n).uniform_(*scale_range)
    # affine_grid uses coordinates from -1 to 1, so a shift of 12% of the image is 0.24
    tx = (torch.rand(n) * 2 - 1) * max_shift * 2
    ty = (torch.rand(n) * 2 - 1) * max_shift * 2

    cos = torch.cos(angle) / scale
    sin = torch.sin(angle) / scale
    theta = torch.stack([
        torch.stack([cos, -sin, tx], dim=1),
        torch.stack([sin, cos, ty], dim=1),
    ], dim=1)  # shape (n, 2, 3)

    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)

    # thicken strokes on a random subset, mimicking a fat finger or brush
    mask = torch.rand(n) < thicken_prob
    if mask.any():
        out[mask] = F.max_pool2d(out[mask], kernel_size=3, stride=1, padding=1)
    return out


@torch.no_grad()
def evaluate(model, X, y, batch_size=1024):
    model.eval()
    correct = 0
    for i in range(0, len(X), batch_size):
        logits = model(X[i:i + batch_size])
        correct += (logits.argmax(dim=1) == y[i:i + batch_size]).sum().item()
    return correct / len(X)


def save_aug_preview(X, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 8, figsize=(8, 4))
    for col in range(8):
        original = X[col:col + 1]
        axes[0, col].imshow(original[0, 0], cmap="gray")
        for row in range(1, 4):
            axes[row, col].imshow(augment(original)[0, 0], cmap="gray")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("original", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview", action="store_true", help="save an augmentation preview and exit")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    X_train, y_train, X_val, y_val = load_data()

    if args.preview:
        save_aug_preview(X_train, ARTIFACTS_DIR / "augmentation_preview.png")
        return

    num_classes = int(y_train.max()) + 1
    model = SketchCNN(num_classes=num_classes)
    n_params = count_parameters(model)
    print(f"Training on {len(X_train)} images, validating on {len(X_val)}, {n_params:,} parameters")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(X_train) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_epoch
    )

    best_acc = 0.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.time()
        perm = torch.randperm(len(X_train))
        running_loss = 0.0
        for i in range(0, len(X_train), args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb = augment(X_train[idx])
            yb = y_train[idx]

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * len(idx)

        train_loss = running_loss / len(X_train)
        val_acc = evaluate(model, X_val, y_val)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        print(f"epoch {epoch:2d}/{args.epochs}  loss {train_loss:.4f}  val_acc {val_acc:.4f}  ({time.time() - start:.0f}s)")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), ARTIFACTS_DIR / "wreck_a_sketch.pt")

    metrics = {
        "best_val_accuracy": best_acc,
        "epochs": args.epochs,
        "parameters": n_params,
        "history": history,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Best val accuracy {best_acc:.4f}. Saved artifacts/wreck_a_sketch.pt and metrics.json")


if __name__ == "__main__":
    main()