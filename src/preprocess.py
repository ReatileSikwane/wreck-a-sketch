import numpy as np
import torch
from PIL import Image

IMG_SIZE = 28
TARGET_SIZE = 26      # longest side of the drawing after resizing, leaving a 2 px margin
INK_THRESHOLD = 30    # ink values (0 to 255) below this are treated as background noise
MIN_INK_PIXELS = 10   # fewer ink pixels than this counts as an empty canvas


def to_ink(image) -> np.ndarray:
    """Any gray, RGB or RGBA image -> float array with bright strokes on a dark background."""
    img = np.asarray(image)
    if img.ndim == 2:
        gray = img.astype(np.float32)
    else:
        rgb = img[..., :3].astype(np.float32)
        if img.shape[-1] == 4:
            alpha = img[..., 3:4].astype(np.float32) / 255.0
            rgb = rgb * alpha + 255.0 * (1.0 - alpha)  # composite onto white
        gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return 255.0 - gray  # invert: strokes become bright, background dark


def to_tensor(arr28: np.ndarray) -> torch.Tensor:
    """28x28 uint8 -> (1, 1, 28, 28) float32 in [0, 1], the same scaling used in training."""
    return torch.from_numpy(arr28).float().div(255.0).reshape(1, 1, IMG_SIZE, IMG_SIZE)


def preprocess(image):
    """Raw canvas image -> (28x28 uint8 array, model-ready tensor), or None if nothing is drawn."""
    ink = to_ink(image)
    mask = ink > INK_THRESHOLD
    if mask.sum() < MIN_INK_PIXELS:
        return None

    ys, xs = np.where(mask)
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape

    scale = TARGET_SIZE / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    small = Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)).resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )
    small = np.asarray(small, dtype=np.float32)

    peak = small.max()
    if peak > 0:
        small = small * (255.0 / peak)

    frame = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    top = (IMG_SIZE - new_h) // 2
    left = (IMG_SIZE - new_w) // 2
    frame[top:top + new_h, left:left + new_w] = small

    arr28 = frame.round().astype(np.uint8)
    return arr28, to_tensor(arr28)