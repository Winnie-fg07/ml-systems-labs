"""Shared helpers for Lab 9: the protocol constants, the model, the ONNX session and the timers.

Run every script from the repo root, e.g.  python lab09\\src\\latency.py
Workload under test: the Lab 7 baseline Fashion-MNIST CNN (BigCNN, 997,434 params, float32, CPU),
loaded from lab07\\results\\baseline.pt, and its ONNX export from lab08\\results\\baseline.onnx.
"""
import json
import os
import platform
import random
import statistics
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- protocol (Part 1)
SEED = 42
WARMUP = 10
REPS = 100
RESULTS = os.path.join("lab09", "results")
LAB7_CKPT = os.path.join("lab07", "results", "baseline.pt")
LAB8_ONNX = os.path.join("lab08", "results", "baseline.onnx")
MAX_THREADS = os.cpu_count()          # logical cores
DEFAULT_THREADS = torch.get_num_threads()   # what PyTorch picks by itself (physical cores)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=2)


# ---------------------------------------------------------------- model (same as Lab 7)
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


def load_model():
    if not os.path.exists(LAB7_CKPT):
        raise FileNotFoundError(f"{LAB7_CKPT} not found. Run from the repo root (cd ml-systems-labs).")
    m = BigCNN()
    m.load_state_dict(torch.load(LAB7_CKPT, map_location="cpu"))
    return m.eval()


def onnx_session(threads=None):
    """ONNX Runtime session on the CPU. Re-exports the model if the Lab 8 .onnx file is missing."""
    import onnxruntime as ort
    if not os.path.exists(LAB8_ONNX):
        import inspect
        os.makedirs(os.path.dirname(LAB8_ONNX), exist_ok=True)
        kw = dict(input_names=["input"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            kw["dynamo"] = False
        torch.onnx.export(load_model(), torch.randn(1, 1, 28, 28), LAB8_ONNX, **kw)
        print(f"(re-exported {LAB8_ONNX})")
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    return ort.InferenceSession(LAB8_ONNX, so, providers=["CPUExecutionProvider"])


def sample_input(batch=1):
    """Same input every time: a fixed random tensor with seed 42."""
    g = torch.Generator().manual_seed(SEED)
    return torch.randn(batch, 1, 28, 28, generator=g)


# ---------------------------------------------------------------- timing
def time_calls(fn, x, reps=REPS, warmup=WARMUP):
    """Returns (warmup_times_ms, measured_times_ms). Each call timed alone with perf_counter."""
    def one():
        t0 = time.perf_counter()
        fn(x)
        return (time.perf_counter() - t0) * 1000
    w = [one() for _ in range(warmup)]
    m = [one() for _ in range(reps)]
    return w, m


def pct(times):
    a = np.asarray(times)
    return dict(p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)),
                p99=float(np.percentile(a, 99)), mean=float(a.mean()), std=float(a.std(ddof=1)),
                min=float(a.min()), max=float(a.max()), n=len(a))


def cpu_name():
    """Marketing name of the CPU (e.g. 'Intel(R) Core(TM) i7-13700H'), read from the Windows registry."""
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor()


def env_info():
    import psutil
    info = dict(cpu_name=cpu_name(), python=platform.python_version(), os=f"{platform.system()} {platform.release()}",
                machine=platform.machine(), processor=platform.processor(),
                logical_cores=os.cpu_count(), physical_cores=psutil.cpu_count(logical=False),
                ram_gb=round(psutil.virtual_memory().total / 2**30, 1),
                torch=torch.__version__, torch_threads=torch.get_num_threads())
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
    except ImportError:
        info["onnxruntime"] = None
    b = psutil.sensors_battery()
    info["plugged_in"] = None if b is None else bool(b.power_plugged)
    info["battery_percent"] = None if b is None else b.percent
    f = psutil.cpu_freq()
    info["cpu_freq_mhz"] = None if f is None else dict(current=f.current, max=f.max)
    return info


def median(x):
    return statistics.median(x)
