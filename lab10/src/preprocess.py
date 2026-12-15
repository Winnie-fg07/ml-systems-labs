"""Input schema: one image, 28x28 grayscale float32, values in [0, 1] (raw / 255).
Model input: standardised (x - 0.2860) / 0.3530, shape (1, 1, 28, 28).
Output schema: 10 class probabilities, predicted class, confidence."""
import hashlib

import numpy as np
import torch

from settings import CFG

H = W = 28
MEAN, STD = CFG["mean"], CFG["std"]


class InputError(ValueError):
    """Image does not follow the input schema (returned as HTTP 400)."""


def validate_image(image):
    if not isinstance(image, (list, tuple, np.ndarray)):
        raise InputError("image must be a 28x28 array: a list of 28 rows, each with 28 numbers")
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError):
        raise InputError("image must be a 28x28 array of numbers (rows have different lengths "
                         "or contain non-numbers)")
    if arr.shape != (H, W):
        raise InputError(f"image must have shape [28, 28], got {list(arr.shape)}")
    if not np.isfinite(arr).all():
        raise InputError("image contains NaN or infinite values")
    lo, hi = float(arr.min()), float(arr.max())
    if lo < 0.0 or hi > 1.0:
        raise InputError(f"pixel values must be in [0, 1] (grayscale divided by 255), "
                         f"got min {lo:.3f}, max {hi:.3f}")
    return arr


def normalize(arr):
    return ((arr - MEAN) / STD).astype(np.float32)


def to_tensor(arr):
    return torch.from_numpy(normalize(arr)).reshape(1, 1, H, W)


def to_batch(arrs):
    arrs = np.asarray(arrs, dtype=np.float32)
    return torch.from_numpy(normalize(arrs)).reshape(-1, 1, H, W)


def input_hash(arr):
    """Short fingerprint of the exact input (find duplicates without logging the image)."""
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]


def features(arr):
    """Logged with every request, used for drift detection."""
    return dict(input_mean=round(float(arr.mean()), 5), input_std=round(float(arr.std()), 5))