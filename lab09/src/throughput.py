"""Part 3: throughput (samples/s) against batch size [1,2,4,8,16,32,64,128].
Run:  python lab09/src/throughput.py"""
import os

import matplotlib.pyplot as plt
import torch

from common import RESULTS, WARMUP, REPS, set_seed, load_model, sample_input, time_calls, pct, save_json

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]

if __name__ == "__main__":
    set_seed()
    model = load_model()
    rows = []
    print(f"threads = {torch.get_num_threads()}")
    print(f"{'batch':>5} {'p50 ms':>9} {'p95 ms':>9} {'ms/sample':>10} {'samples/s':>11} {'(p95-based)':>11}")
    with torch.inference_mode():
        for b in BATCHES:
            _, meas = time_calls(model, sample_input(b), REPS, WARMUP)
            s = pct(meas)
            r = dict(batch=b, **s, throughput=b / (s["p50"] / 1000), throughput_p95=b / (s["p95"] / 1000))
            rows.append(r)
            print(f"{b:5d} {s['p50']:9.3f} {s['p95']:9.3f} {s['p50'] / b:10.4f} {r['throughput']:11.0f} {r['throughput_p95']:11.0f}")
    save_json(rows, "throughput.json")

    bs = [r["batch"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(bs, [r["throughput"] for r in rows], "o-", label="from p50")
    ax[0].plot(bs, [r["throughput_p95"] for r in rows], "s--", alpha=0.7, label="from p95")
    ax[0].set_xscale("log", base=2)
    ax[0].set(xlabel="batch size", ylabel="throughput (samples/s)", title="Throughput vs batch size")
    ax[0].legend()
    ax[1].plot(bs, [r["p50"] for r in rows], "o-", color="tab:red")
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set(xlabel="batch size", ylabel="latency per batch, p50 (ms)", title="Latency cost of batching")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "throughput.png"), dpi=120)
    print("saved lab09\\results\\throughput.json and throughput.png")
