"""Part 7: PyTorch vs ONNX Runtime under the SAME protocol (batch 1, warm-up 10, 100 reps, seed 42,
same input, same thread count), repeated in ROUNDS independent rounds with the order alternated,
so the difference can be compared to the run-to-run variation.
Run:  python lab09/src/compare.py   (about 1 minute)"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (RESULTS, WARMUP, REPS, SEED, DEFAULT_THREADS, set_seed, load_model, onnx_session,
                    sample_input, time_calls, pct, save_json)

ROUNDS = 10
THREAD_SETTINGS = [1, DEFAULT_THREADS]


def boot_ci(a, b, n=10000, seed=SEED):
    """95% bootstrap CI of mean(a) - mean(b) (a, b = per-round p50s)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


if __name__ == "__main__":
    set_seed()
    model = load_model()
    x = sample_input(1)
    xn = x.numpy()
    out = {}
    for th in THREAD_SETTINGS:
        torch.set_num_threads(th)
        sess = onnx_session(threads=th)
        fns = {"pytorch": model, "onnxruntime": lambda _: sess.run(None, {"input": xn})}
        p50s = {k: [] for k in fns}
        allt = {k: [] for k in fns}
        with torch.inference_mode():
            for r in range(ROUNDS):
                order = list(fns) if r % 2 == 0 else list(fns)[::-1]
                for k in order:
                    _, t = time_calls(fns[k], x, REPS, WARMUP)
                    p50s[k].append(pct(t)["p50"])
                    allt[k] += t
        pt, ox = p50s["pytorch"], p50s["onnxruntime"]
        diff = float(np.mean(pt) - np.mean(ox))
        lo, hi = boot_ci(pt, ox)
        spread = max(np.ptp(pt), np.ptp(ox))       # run-to-run variation: range of the round p50s
        exceeds = (lo > 0 or hi < 0) and abs(diff) > spread
        out[str(th)] = dict(threads=th, rounds=ROUNDS, p50_rounds=p50s,
                            pooled={k: pct(v) for k, v in allt.items()},
                            mean_p50_ms={k: float(np.mean(v)) for k, v in p50s.items()},
                            std_p50_ms={k: float(np.std(v, ddof=1)) for k, v in p50s.items()},
                            cv_pct={k: float(100 * np.std(v, ddof=1) / np.mean(v)) for k, v in p50s.items()},
                            diff_ms=diff, ci95=[lo, hi], speedup=float(np.mean(pt) / np.mean(ox)),
                            run_to_run_range_ms=float(spread), exceeds_variation=bool(exceeds))
        o = out[str(th)]
        print(f"\n=== threads = {th}  ({ROUNDS} rounds x {REPS} calls, batch 1) ===")
        print(f"{'runtime':12s} {'mean p50':>9} {'std':>7} {'CV':>6} {'min-max of round p50s':>24} {'pooled p95':>10} {'p99':>8}")
        for k in fns:
            v = p50s[k]
            print(f"{k:12s} {np.mean(v):9.4f} {np.std(v, ddof=1):7.4f} {o['cv_pct'][k]:5.1f}% "
                  f"{min(v):11.4f} - {max(v):.4f} {o['pooled'][k]['p95']:10.4f} {o['pooled'][k]['p99']:8.4f}")
        print(f"difference PyTorch - ORT = {diff:.4f} ms, 95% CI [{lo:.4f}, {hi:.4f}], speedup {o['speedup']:.2f}x")
        print(f"largest run-to-run range = {spread:.4f} ms -> difference "
              f"{'EXCEEDS' if exceeds else 'does NOT exceed'} run-to-run variation")
    torch.set_num_threads(DEFAULT_THREADS)
    save_json(out, "compare.json")

    fig, ax = plt.subplots(1, len(THREAD_SETTINGS), figsize=(6 * len(THREAD_SETTINGS), 4))
    for a, th in zip(np.atleast_1d(ax), THREAD_SETTINGS):
        o = out[str(th)]
        a.boxplot([o["p50_rounds"]["pytorch"], o["p50_rounds"]["onnxruntime"]], labels=["PyTorch", "ONNX Runtime"])
        for i, k in enumerate(("pytorch", "onnxruntime"), 1):
            a.scatter(np.full(ROUNDS, i) + np.random.uniform(-0.08, 0.08, ROUNDS), o["p50_rounds"][k], s=15, alpha=0.7)
        a.set(ylabel="p50 latency per round (ms)", title=f"{th} thread(s): {o['speedup']:.1f}x, "
              f"CI [{o['ci95'][0]:.3f}, {o['ci95'][1]:.3f}] ms")
        a.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "compare.png"), dpi=120)
    print("\nsaved lab09/results/compare.json and compare.png")
