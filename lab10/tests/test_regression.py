"""Accuracy on the fixed 1000 test images must be >= Lab 8 accuracy - 0.02 (= 0.898)."""
import numpy as np
import torch

from model_def import load_model
from preprocess import to_batch
from settings import CFG, THRESHOLD, p


def test_accuracy_on_fixed_1000(fixed_set):
    x, y = fixed_set
    assert len(y) == 1000
    model, _ = load_model(p(CFG["model_path"]))
    with torch.inference_mode():
        pred = model(to_batch(x)).argmax(1).numpy()
    acc = float((pred == y).mean())
    print(f"\nfixed-1000 accuracy = {acc:.4f}, threshold = {THRESHOLD}")
    assert acc >= THRESHOLD, f"accuracy {acc:.4f} fell below threshold {THRESHOLD}"


def test_api_agrees_with_model(client, fixed_set):
    """The service (JSON in, JSON out) gives the same class as the model called directly."""
    x, _ = fixed_set
    model, _ = load_model(p(CFG["model_path"]))
    with torch.inference_mode():
        direct = model(to_batch(x[:20])).argmax(1).numpy()
    served = [client.post("/predict", json={"image": x[i].tolist()}).json()["prediction"] for i in range(20)]
    assert np.array_equal(direct, served)