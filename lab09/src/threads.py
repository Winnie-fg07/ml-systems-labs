"""Part 4: vary CPU threads [1,2,4,8,max], find where it stops improving, plot speedup vs ideal.
Measured at batch 1 (the workload of the protocol) and batch 64 (enough work to split across threads).
Run:  python lab09/src/threads.py"""
import os

import matplotlib.pyplot as plt
import torch

from common import RESULTS, WARMUP, REPS, MAX_THREADS, DEFAULT_THREADS, set_seed, load_model, sample_input, time_calls, pct, save_json

THREADS = sorted(set([1, 2, 4, 8, DEFAULT_THREADS, MAX_THREADS]))   # lab list + 14 physical cores
BATCHES = [1, 64]

if __name__ == "__main__":
    set_seed()
    model = load_model()
    default = torch.get_num_threads()
    res = {}
    with torch.inference_mode():
        for b in BATCHES:
            x = sample_input(b)
            res[b] = []
            for t in THREADS:
                torch.set_num_threads(t)
                _, meas = time_calls(model, x, REPS, WARMUP)
                res[b].append(dict(threads=t, **pct(meas)))
            base = res[b][0]["p50"]
            print(f"\nbatch {b}:  {'threads':>7} {'p50 ms':>9} {'p95 ms':>9} {'speedup':>8} {'ideal':>6} {'efficiency':>10}")
            for r in res[b]:
                r["speedup"] = base / r["p50"]
                r["efficiency"] = r["speedup"] / r["threads"]
                print(f"{'':10s}{r['threads']:7d} {r['p50']:9.3f} {r['p95']:9.3f} {r['speedup']:8.2f} "
                      f"{r['threads']:6d} {r['efficiency']:10.0%}")
    torch.set_num_threads(default)
    save_json({str(k): v for k, v in res.items()}, "threads.json")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(THREADS, THREADS, "k--", label="ideal linear")
    for b in BATCHES:
        ax[0].plot(THREADS, [r["speedup"] for r in res[b]], "o-", label=f"batch {b}")
        ax[1].plot(THREADS, [r["p50"] for r in res[b]], "o-", label=f"batch {b}")
    ax[0].set(xlabel="threads", ylabel="speedup vs 1 thread", title="Thread scaling vs ideal")
    ax[0].legend()
    ax[1].set_yscale("log")
    ax[1].set(xlabel="threads", ylabel="p50 latency (ms, log)", title="Latency vs threads")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "threads.png"), dpi=120)
    print(f"\n(max = os.cpu_count() = {MAX_THREADS} logical cores; PyTorch default = {default})")
    print("saved lab09\\results\\threads.json and threads.png")
