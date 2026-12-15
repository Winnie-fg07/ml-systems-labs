"""Run ONCE:  python lab10\\src\\make_artifacts.py"""
import json
import os
import shutil

import numpy as np
import torch
from torch.utils.data import random_split
from torchvision import datasets

from model_def import load_model
from preprocess import to_batch
from settings import CFG, THRESHOLD, p

SEED = 42
src = p("lab07", "results", "baseline.pt")
dst = p(CFG["model_path"])
for d in ("lab10/model", "lab10/fixtures", "lab10/results", "lab10/logs"):
    os.makedirs(p(d), exist_ok=True)
shutil.copyfile(src, dst)
print(f"model artifact: {src} -> {dst}")

test = datasets.FashionMNIST(p("data"), train=False, download=True)
full = datasets.FashionMNIST(p("data"), train=True, download=True)
rng = np.random.default_rng(SEED)

idx = np.sort(rng.choice(len(test), 1000, replace=False))          # fixed 1000 test images
x, y = test.data[idx].numpy(), test.targets[idx].numpy()
np.savez_compressed(p(CFG["test_set"]), x=x, y=y, idx=idx)

train, _ = random_split(full, [55000, 5000], generator=torch.Generator().manual_seed(SEED))
ref_idx = np.sort(rng.choice(np.array(train.indices), 5000, replace=False))   # drift reference
xr = full.data[ref_idx].numpy().astype(np.float32) / 255
np.savez_compressed(p(CFG["reference"]), mean=xr.mean(axis=(1, 2)), std=xr.std(axis=(1, 2)), idx=ref_idx)

model, info = load_model(dst)
with torch.inference_mode():
    acc1000 = float((model(to_batch(x / 255)).argmax(1).numpy() == y).mean())
    xt, yt = test.data.numpy() / 255, test.targets.numpy()
    pred = np.concatenate([model(to_batch(xt[i:i + 1000])).argmax(1).numpy() for i in range(0, len(xt), 1000)])
    acc10k = float((pred == yt).mean())

out = dict(**info, acc_fixed_1000=acc1000, acc_test_10k=acc10k, lab8_accuracy=CFG["lab8_accuracy"],
           regression_threshold=THRESHOLD, ref_mean_of_means=float(xr.mean()))
with open(p("lab10", "results", "artifact.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
print(f"\nthreshold = {THRESHOLD}  ->  fixed-1000 accuracy {acc1000:.4f} "
      f"{'PASSES' if acc1000 >= THRESHOLD else 'FAILS'}")