"""Part 2: single-sample latency p50/p95/p99, histogram, and cold-start effects.
Run in a FRESH process so the very first call is a real cold start:  python lab09/src/latency.py"""
import os
import time

t_start = time.perf_counter()
import torch                                   # noqa: E402  (import time is part of cold start)
t_import = time.perf_counter()

import matplotlib.pyplot as plt                # noqa: E402
import numpy as np                             # noqa: E402

from common import RESULTS, WARMUP, REPS, set_seed, load_model, sample_input, time_calls, pct, save_json  # noqa: E402

if __name__ == "__main__":
    set_seed()
    t0 = time.perf_counter()
    model = load_model()
    load_ms = (time.perf_counter() - t0) * 1000
    x = sample_input(1)
    with torch.inference_mode():
        warm, meas = time_calls(model, x, REPS, WARMUP)
    s = pct(meas)
    res = dict(import_torch_ms=(t_import - t_start) * 1000, load_model_ms=load_ms,
               first_call_ms=warm[0], warmup_ms=warm, measured=s, measured_ms=meas)
    save_json(res, "latency.json")

    print(f"import torch      {res['import_torch_ms']:8.1f} ms")
    print(f"load checkpoint   {load_ms:8.1f} ms")
    print(f"warm-up calls (ms): " + " ".join(f"{t:.3f}" for t in warm))
    print(f"first call is {warm[0] / s['p50']:.1f}x the steady-state p50")
    print(f"\nsteady state over {REPS} calls (ms): p50 {s['p50']:.3f}  p95 {s['p95']:.3f}  p99 {s['p99']:.3f}  "
          f"mean {s['mean']:.3f}  std {s['std']:.3f}  min {s['min']:.3f}  max {s['max']:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(meas, bins=30, color="tab:blue", alpha=0.8)
    for k, c in (("p50", "green"), ("p95", "orange"), ("p99", "red")):
        ax[0].axvline(s[k], color=c, ls="--", label=f"{k} = {s[k]:.3f} ms")
    ax[0].set(xlabel="latency (ms)", ylabel="count", title=f"Batch-1 latency, {REPS} calls after {WARMUP} warm-up")
    ax[0].legend()
    allt = warm + meas
    ax[1].plot(range(1, len(allt) + 1), allt, ".-", lw=0.7)
    ax[1].axvspan(0.5, WARMUP + 0.5, color="grey", alpha=0.2, label="warm-up (not counted)")
    ax[1].set_yscale("log")
    ax[1].set(xlabel="call number", ylabel="latency (ms, log)", title="Cold start: every call in order")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "latency.png"), dpi=120)
    print("saved lab09\\results\\latency.json and latency.png")