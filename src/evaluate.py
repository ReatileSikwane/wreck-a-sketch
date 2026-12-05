import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from src.model import SketchCNN
from src.train import load_data

ARTIFACTS_DIR = Path("artifacts")
WEIGHTS_PATH = ARTIFACTS_DIR / "wreck_a_sketch.pt"


@torch.no_grad()
def predict_all(model, X, batch_size=1024):
    model.eval()
    preds = [model(X[i:i + batch_size]).argmax(dim=1) for i in range(0, len(X), batch_size)]
    return torch.cat(preds).numpy()


@torch.no_grad()
def benchmark_latency(model, threads, runs=300, warmup=50):
    torch.set_num_threads(threads)
    model.eval()
    x = torch.rand(1, 1, 28, 28)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - start) * 1000)
    return {
        "threads": threads,
        "median_ms": round(float(np.median(times)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
    }


def save_confusion_plot(cm, labels, path):
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Validation confusion matrix (row-normalized)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"Saved {path}")


def main():
    default_threads = torch.get_num_threads()
    labels = json.loads((ARTIFACTS_DIR / "labels.json").read_text())
    _, _, X_val, y_val = load_data()

    model = SketchCNN(num_classes=len(labels))
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    model.eval()

    preds = predict_all(model, X_val)
    y_true = y_val.numpy()
    accuracy = float((preds == y_true).mean())
    print(f"Reloaded weights, validation accuracy: {accuracy:.4f}")

    cm = confusion_matrix(y_true, preds)
    per_class = {labels[i]: round(float(cm[i, i] / cm[i].sum()), 4) for i in range(len(labels))}
    print("\nPer-class accuracy (worst first):")
    for name, acc in sorted(per_class.items(), key=lambda kv: kv[1]):
        print(f"  {name:10s} {acc:.3f}")

    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    top = np.dstack(np.unravel_index(np.argsort(off_diag.ravel())[::-1][:8], off_diag.shape))[0]
    print("\nMost common mistakes (true -> predicted):")
    top_confusions = []
    for t, p in top:
        print(f"  {labels[t]:10s} -> {labels[p]:10s} {off_diag[t, p]} times")
        top_confusions.append({"true": labels[t], "predicted": labels[p], "count": int(off_diag[t, p])})

    save_confusion_plot(cm, labels, ARTIFACTS_DIR / "confusion_matrix.png")

    latency = [benchmark_latency(model, threads=1), benchmark_latency(model, threads=default_threads)]
    print("\nCPU latency for one 28x28 image:")
    for entry in latency:
        print(f"  {entry['threads']} thread(s): median {entry['median_ms']} ms, p95 {entry['p95_ms']} ms")

    size_mb = WEIGHTS_PATH.stat().st_size / 1e6
    print(f"\nWeights file: {size_mb:.2f} MB")

    metrics_path = ARTIFACTS_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics.update({
        "reloaded_val_accuracy": round(accuracy, 4),
        "per_class_accuracy": per_class,
        "top_confusions": top_confusions,
        "cpu_latency": latency,
        "weights_size_mb": round(size_mb, 3),
    })
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print("Updated artifacts/metrics.json")


if __name__ == "__main__":
    main()