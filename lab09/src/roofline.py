"""Part 5: roofline-style experiment.
  - matmul n x n (float32), n in [128..2048]:  achieved FLOP/s = 2*n^3 / time
  - element-wise add c = a + b of N floats:    achieved bandwidth = 3*4*N / time  (read a, read b, write c)
  - our CNN at batch 1 and 128 placed on the same plot (model-to-hardware mapping)
Peaks are the published numbers for the i7-13650HX (Intel spec page). n=2048 uses 30 reps instead of 100 (each call ~20 ms+).
Run:  python lab09/src/roofline.py"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from common import RESULTS, WARMUP, REPS, set_seed, load_model, sample_input, time_calls, pct, save_json

# ---- published peaks (theoretical upper bounds) ----
CPU_NAME = "Intel Core i7-13650HX"
PEAK_GFLOPS = 1401.6   # fp32, AVX2 FMA at max turbo: 6 P x 4.9 GHz x 32 + 8 E x 3.6 GHz x 16 FLOP/cycle
PEAK_GBS = 76.8        # Intel spec: max memory bandwidth (DDR5-4800 dual channel = 2 x 8 B x 4.8 GT/s)

SIZES = [128, 256, 512, 1024, 2048]
ADD_N = [2 ** 16, 2 ** 20, 2 ** 22, 2 ** 24, 2 ** 26]   # 64K .. 64M floats (0.25 MB .. 256 MB per tensor)


def cnn_flops_bytes(model, batch):
    """FLOPs = 2 x MACs of conv + linear layers; bytes = weights + input + output + activations (float32)."""
    st = {"macs": 0, "act": 0}

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            st["macs"] += m.weight.numel() * out.shape[2] * out.shape[3] * out.shape[0]
        else:
            st["macs"] += m.weight.numel() * out.shape[0]
        st["act"] += out.numel()

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.inference_mode():
        model(sample_input(batch))
    for h in hs:
        h.remove()
    params = sum(p.numel() for p in model.parameters())
    return 2 * st["macs"], 4 * (params + batch * 28 * 28 + 2 * st["act"])


if __name__ == "__main__":
    set_seed()
    ridge = PEAK_GFLOPS / PEAK_GBS
    print(f"CPU {CPU_NAME}: peak {PEAK_GFLOPS:.0f} GFLOP/s, {PEAK_GBS:.1f} GB/s -> ridge point {ridge:.1f} FLOP/byte")
    print(f"threads = {torch.get_num_threads()}\n")
    rows = []
    with torch.inference_mode():
        for n in SIZES:
            a, b = torch.randn(n, n), torch.randn(n, n)
            c = torch.empty(n, n)
            reps = REPS if n <= 1024 else 30
            _, t = time_calls(lambda _: torch.mm(a, b, out=c), None, reps, WARMUP)
            s = pct(t)
            flops, byts = 2 * n ** 3, 3 * 4 * n * n
            rows.append(dict(kind="matmul", size=n, p50_ms=s["p50"], p95_ms=s["p95"], flops=flops, bytes=byts,
                             ai=flops / byts, gflops=flops / (s["p50"] / 1e3) / 1e9, gbs=byts / (s["p50"] / 1e3) / 1e9))
        for N in ADD_N:
            a, b = torch.randn(N), torch.randn(N)
            c = torch.empty(N)
            _, t = time_calls(lambda _: torch.add(a, b, out=c), None, REPS, WARMUP)
            s = pct(t)
            flops, byts = N, 3 * 4 * N
            rows.append(dict(kind="add", size=N, p50_ms=s["p50"], p95_ms=s["p95"], flops=flops, bytes=byts,
                             ai=flops / byts, gflops=flops / (s["p50"] / 1e3) / 1e9, gbs=byts / (s["p50"] / 1e3) / 1e9))
        model = load_model()
        for bsz in (1, 128):
            flops, byts = cnn_flops_bytes(model, bsz)
            _, t = time_calls(model, sample_input(bsz), REPS, WARMUP)
            s = pct(t)
            rows.append(dict(kind="cnn", size=bsz, p50_ms=s["p50"], p95_ms=s["p95"], flops=flops, bytes=byts,
                             ai=flops / byts, gflops=flops / (s["p50"] / 1e3) / 1e9, gbs=byts / (s["p50"] / 1e3) / 1e9))

    print(f"{'kind':7s} {'size':>9} {'p50 ms':>10} {'AI F/B':>8} {'GFLOP/s':>9} {'GB/s':>8} {'%peakF':>7} {'%peakBW':>8}  bound by")
    for r in rows:
        r["bound"] = "compute" if r["ai"] >= ridge else "memory"
        r["pct_peak_flops"] = 100 * r["gflops"] / PEAK_GFLOPS
        r["pct_peak_bw"] = 100 * r["gbs"] / PEAK_GBS
        print(f"{r['kind']:7s} {r['size']:9d} {r['p50_ms']:10.4f} {r['ai']:8.2f} {r['gflops']:9.1f} {r['gbs']:8.1f} "
              f"{r['pct_peak_flops']:6.1f}% {r['pct_peak_bw']:7.1f}%  {r['bound']}")
    save_json(dict(cpu=CPU_NAME, peak_gflops=PEAK_GFLOPS, peak_gbs=PEAK_GBS, ridge=ridge, rows=rows), "roofline.json")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ai = np.logspace(-2, 3, 200)
    ax.plot(ai, np.minimum(PEAK_GFLOPS, PEAK_GBS * ai), "k-", lw=2, label="roofline (published peaks)")
    ax.axvline(ridge, color="grey", ls=":", label=f"ridge {ridge:.1f} FLOP/B")
    for kind, mk, col in (("matmul", "o", "tab:blue"), ("add", "s", "tab:red"), ("cnn", "^", "tab:green")):
        rr = [r for r in rows if r["kind"] == kind]
        ax.scatter([r["ai"] for r in rr], [r["gflops"] for r in rr], marker=mk, color=col, s=50, label=kind, zorder=3)
        for r in rr:
            lab = f"n={r['size']}" if kind == "matmul" else (f"N=2^{int(np.log2(r['size']))}" if kind == "add" else f"CNN b{r['size']}")
            ax.annotate(lab, (r["ai"], r["gflops"]), textcoords="offset points", xytext=(5, -10), fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlabel="arithmetic intensity (FLOP/byte)", ylabel="achieved GFLOP/s", title=f"Roofline: {CPU_NAME}")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "roofline.png"), dpi=120)
    print("saved lab09\\results\\roofline.json and roofline.png")