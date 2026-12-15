"""The deployed model: Lab 7 baseline Fashion-MNIST CNN (BigCNN, 997,434 params, fp32)."""
import hashlib
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
LOAD_COUNT = 0   # how many times load_model ran (the service must load it once)


class BigCNN(nn.Module):
    def __init__(self, c1=32, c2=64, c3=128, hidden=144):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.conv3(x))
        x = torch.flatten(x, 1)
        return self.fc2(F.relu(self.fc1(x)))


def load_model(path):
    """Returns (model in eval mode, info dict identifying the exact artifact)."""
    global LOAD_COUNT
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run  python lab10\\src\\make_artifacts.py  first.")
    m = BigCNN()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    m.eval()
    LOAD_COUNT += 1
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    info = dict(model_file=os.path.basename(path), model_sha256=sha[:12],
                params=sum(q.numel() for q in m.parameters()),
                size_kb=round(os.path.getsize(path) / 1024, 1))
    return m, info