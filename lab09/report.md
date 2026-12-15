# Lab 9: Benchmarking and acceleration concepts

## Goal

Measure the Lab 7 Fashion-MNIST CNN on a laptop CPU the way a benchmark should be done: write the protocol first, then report latency percentiles (not one run), throughput against batch size and thread count, place the workloads on a roofline, estimate the energy and carbon of training and inference, and compare PyTorch with ONNX Runtime against the run-to-run variation (Reddi Ch. 11 §11.3–11.4, Ch. 12 §12.4–12.9, Ch. 18 §18.3).

## Method

- **Protocol (Part 1):** written before any measurement in [`protocol.md`](protocol.md), following the Ch. 12.4 benchmark components (task, model, data, metrics, harness, system under test, run rules). Workload = batch-1 inference of the Lab 7 baseline `BigCNN` (997,434 params, float32, test acc 0.9180) and its Lab 8 ONNX export. Warm-up 10 calls (timed but kept apart), 100 timed calls, seed 42, one fixed input tensor. `time.perf_counter()` around each call, inside `torch.inference_mode()`.
- **System under test:** 13th Gen Intel Core i7-13650HX (6 P-cores + 8 E-cores, 14 cores / 20 threads, turbo up to 4.9 GHz, 24 MB L3), 23.7 GB DDR5-4800, Windows 10, Python 3.11.8, torch 2.3.1+cpu (14 threads by default), onnxruntime 1.18.0. Controlled conditions checked by `src/env_check.py` before measuring: plugged in, "Best performance" power mode, other apps closed, CPU load 3.8% (saved in `results/env.json`).
- **Scripts** (`lab09/src/`, run from the repo root): `env_check.py` (Part 1), `latency.py` (2), `throughput.py` (3), `threads.py` (4), `roofline.py` (5), `energy.py` (6), `compare.py` (7), with shared helpers in `common.py`. Every number below comes from `results/*.json`.

## Results

### 2. Single-sample latency and cold start

| | p50 | p95 | p99 | mean | std | min | max |
|---|---|---|---|---|---|---|---|
| Batch 1, 100 calls after warm-up (ms) | **0.585** | **0.674** | **0.707** | 0.588 | 0.048 | 0.455 | 0.735 |

![Latency histogram and cold start](results/latency.png)

The steady-state distribution is tight: p99 is only 1.2× p50. **Cold start is the outlier:** the first call took **1,205 ms, 2,062× the p50**, because PyTorch initialises its CPU kernels (oneDNN/MKL), allocates memory and fills the caches on the first call. Before that, `import torch` took 1,132 ms and loading the checkpoint took 12 ms. From the second call on, the latency is already at steady state (0.56–0.68 ms). Including that one cold call would push the mean of 100 calls up by about 12 ms, which is why the warm-up calls are excluded and reported separately. For a serverless or scale-to-zero deployment, the cold start (about 2.3 s including the import) is the number that users actually feel.

### 3. Throughput against batch size (14 threads)

| Batch | p50 (ms) | p95 (ms) | ms / sample | Samples/s (p50) | Samples/s (p95) |
|---|---|---|---|---|---|
| 1 | 0.602 | 0.732 | 0.602 | 1,661 | 1,366 |
| 2 | 0.762 | 0.936 | 0.381 | 2,623 | 2,136 |
| 4 | 0.881 | 1.016 | 0.220 | 4,541 | 3,936 |
| 8 | 0.949 | 1.281 | 0.119 | 8,431 | 6,244 |
| 16 | 1.530 | 2.163 | 0.096 | 10,454 | 7,397 |
| 32 | 2.415 | 2.958 | 0.076 | 13,250 | 10,819 |
| 64 | 4.408 | 5.072 | 0.069 | 14,520 | 12,619 |
| 128 | 8.771 | 10.054 | 0.069 | 14,594 | 12,731 |

![Throughput vs batch size](results/throughput.png)

Throughput rises **8.8×**, from 1,661 to 14,594 samples/s, and **saturates at batch 64** (64 → 128 adds 0.5% while latency doubles). Batch 2 costs only 0.16 ms more than batch 1, so about 0.45 ms of the 0.6 ms batch-1 latency is fixed per-call cost (Python, dispatcher, kernel launch), not compute. Batching spreads that cost over more images. The price is latency: a server that waits for 64 requests serves each in about 4.4 ms instead of 0.6 ms.

### 4. Thread scaling

| Threads | Batch 1 p50 (ms) | Speedup | Efficiency | Batch 64 p50 (ms) | Speedup | Efficiency |
|---|---|---|---|---|---|---|
| 1 | 0.635 | 1.00 | 100% | 24.913 | 1.00 | 100% |
| 2 | **0.478** | **1.33** | 66% | 13.367 | 1.86 | 93% |
| 4 | 0.538 | 1.18 | 29% | 7.661 | 3.25 | 81% |
| 8 | 0.582 | 1.09 | 14% | 6.130 | 4.06 | 51% |
| 14 (physical) | 0.628 | 1.01 | 7% | 4.161 | 5.99 | 43% |
| 20 (max, logical) | 0.599 | 1.06 | 5% | 3.498 | **7.12** | 36% |

![Thread scaling vs ideal](results/threads.png)

**Batch 1 stops improving at 2 threads** (1.33×) and is slightly slower after that: one image is too little work to split, so waking and synchronising threads costs more than the work each thread gets. The PyTorch default (14 threads) is actually the *wrong* choice for single-sample inference here (0.628 ms vs 0.478 ms at 2 threads). **Batch 64 keeps improving up to 20 threads but far below ideal** (7.1× vs 20×, 36% efficiency). Efficiency drops below 50% after 8 threads. Reasons: only 6 of the 14 cores are fast P-cores, threads 15–20 are hyper-threads sharing a core, and memory bandwidth and the serial parts of the network (pooling, small fc2, Python) do not scale (Amdahl's law).

### 5. Roofline

Published peaks for the i7-13650HX: compute = 6 P-cores × 4.9 GHz × 32 FP32 FLOP/cycle (AVX2, 2 FMA units × 8 lanes × 2) + 8 E-cores × 3.6 GHz × 16 = **1,401.6 GFLOP/s**. Memory = DDR5-4800 dual channel = **76.8 GB/s** ([Intel spec](https://www.intel.com/content/www/us/en/products/sku/232101/x/specifications.html), RAM speed 4800 MT/s confirmed in Task Manager). Ridge point = 1401.6 / 76.8 = **18.2 FLOP/byte**. Achieved FLOP/s = 2n³ / time for the n×n matmul, and achieved bandwidth = 3 × 4 × N / time for c = a + b (two reads, one write of float32). 14 threads, p50 of 100 calls (30 for n = 2048).

| Workload | Size | p50 (ms) | AI (FLOP/B) | GFLOP/s | GB/s | % peak FLOP/s | % peak BW | Class |
|---|---|---|---|---|---|---|---|---|
| matmul | 128 | 0.048 | 21.3 | 87.2 | 4.1 | 6.2% | 5.3% | compute |
| matmul | 256 | 0.100 | 42.7 | 336.9 | 7.9 | 24.0% | 10.3% | compute |
| matmul | 512 | 0.465 | 85.3 | 577.2 | 6.8 | 41.2% | 8.8% | compute |
| matmul | 1024 | 2.906 | 170.7 | 738.9 | 4.3 | 52.7% | 5.6% | compute |
| matmul | 2048 | 22.054 | 341.3 | **779.0** | 2.3 | **55.6%** | 3.0% | compute |
| add | 64K (0.75 MB) | 0.005 | 0.083 | 13.4 | 160.5 | 1.0% | 209% * | memory (L2) |
| add | 1M (12 MB) | 0.036 | 0.083 | 29.2 | 350.0 | 2.1% | 456% * | memory (L3) |
| add | 4M (48 MB) | 0.674 | 0.083 | 6.2 | 74.7 | 0.4% | 97.3% | memory |
| add | 16M (192 MB) | 5.127 | 0.083 | 3.3 | 39.3 | 0.2% | 51.1% | memory (DRAM) |
| add | 64M (768 MB) | 20.147 | 0.083 | 3.3 | **40.0** | 0.2% | **52.0%** | memory (DRAM) |
| CNN | batch 1 | 0.674 | 3.85 | 24.8 | 6.5 | 1.8% | 8.4% | memory side → overhead-bound |
| CNN | batch 128 | 9.852 | 43.2 | 217.1 | 5.0 | 15.5% | 6.5% | compute |

\* Above 100% because the three arrays fit in the CPU caches, which are much faster than the DRAM roof.

![Roofline](results/roofline.png)

- **Matmul is compute-bound** (AI = n/6, always right of the ridge). It reaches 779 GFLOP/s, **56% of the theoretical peak**, only at n ≥ 1024. Small matrices cannot keep 14 cores busy (per-call and thread-sync overhead). The gap at large n is expected: the peak assumes every core at maximum turbo at the same time, while the real all-core AVX2 clock is lower, and the E-cores run at a lower clock.
- **Element-wise add is memory-bound** (AI = 1/12, far left of the ridge, under 2% of the compute peak). Small arrays live in L2/L3 and beat the DRAM roof (up to 350 GB/s). Once the arrays are far larger than the 24 MB L3, the add settles at **40 GB/s = 52% of the DRAM peak**. Part of that gap is write-allocate: writing `c` first reads its cache lines, so the real traffic is 16 B per element (≈ 53 GB/s, 70%), and laptop memory never sustains the spec number anyway. A real roofline should have one roof per cache level.
- **Model-to-hardware mapping:** the CNN at batch 1 sits left of the ridge (AI 3.85) but reaches only 1.8% of the compute roof and 8.4% of the memory roof. It is limited by neither roof but by per-call overhead (Part 3). At batch 128 the weights are reused 128 times, AI rises to 43, the CNN moves **right of the ridge and becomes compute-bound**, and it achieves 217 GFLOP/s (8.8× more than at batch 1). Batching is what turns this workload into one the hardware can run efficiently.

### 6. Energy and carbon (CodeCarbon)

`OfflineEmissionsTracker`, country Poland (grid intensity **633 g CO₂eq/kWh**), sampling every 1 s, machine-level tracking.

| Run | Work | Time | Energy (Wh) | CPU / RAM (Wh) | CO₂eq (g) | Per item |
|---|---|---|---|---|---|---|
| Training | 1 epoch, 55,000 images (batch 128, Adam) | 18.6 s | 0.4628 | 0.2196 / 0.0459 | **0.293** | 0.0084 mWh / sample |
| Inference | 50,000 single-image calls (5 × test set, batch 1) | 25.1 s | 0.5853 | 0.2961 / 0.0618 | **0.371** | 0.0117 mWh / inference |

- One training run equals about **39,500 single-image inferences**. A model that serves even a million requests a day passes that in under an hour, so **over a deployed model's lifetime inference dominates** (Ch. 18 §18.3.4). A real training run is also much bigger than one epoch (more epochs, hyper-parameter search, reruns), maybe 10–100× this one, which shifts the break-even but not the conclusion.
- Surprisingly, one training sample used **less** energy than one inference (0.7×). Training ran at batch 128, while inference ran at batch 1, which from Part 3 costs about 9× more time per image than batch 128. The batch size matters more for energy per image than training vs inference does.
- **Why these are estimates, not measurements:** (1) the average CPU power is exactly 42.5 W in both runs, so CodeCarbon did not read a power sensor. On Windows without RAPL / Intel Power Gadget it falls back to a constant derived from the TDP. (2) RAM power is a rule of thumb per GB. (3) Machine-level tracking counts the whole laptop, not just our process. (4) The total is larger than CPU + RAM (≈ 0.2 Wh is not CPU or RAM), most likely the idle NVIDIA GPU read through `pynvml`. (5) The grid factor is a yearly national average, not the real mix at that hour (the same runs in France, ≈ 60 g/kWh, would emit about 10× less). (6) Embodied carbon (manufacturing the laptop) and cooling are not included. A wall-socket power meter would be the honest check.

### 7. PyTorch vs ONNX Runtime (same protocol)

Same model (Lab 8 export, outputs equal to PyTorch within 1e-5), same input, batch 1, warm-up 10, 100 calls, same intra-op thread count for both. The 100-call measurement was repeated in **10 rounds** with the order alternated. The table gives the mean and spread of the 10 round p50s. The 95% CI of the difference is a bootstrap over rounds (10,000 resamples).

| Threads | Runtime | Mean p50 (ms) | Std | CV | Range of round p50s | Pooled p95 | Pooled p99 |
|---|---|---|---|---|---|---|---|
| 1 | PyTorch | 0.5376 | 0.0049 | 0.9% | 0.5313 – 0.5483 | 0.5856 | 1.1255 |
| 1 | ONNX Runtime | **0.1930** | 0.0016 | 0.9% | 0.1894 – 0.1962 | 0.2057 | 0.2334 |
| 14 | PyTorch | 0.6407 | 0.0156 | 2.4% | 0.6264 – 0.6783 | 0.7724 | 1.0656 |
| 14 | ONNX Runtime | **0.1114** | 0.0054 | 4.8% | 0.1033 – 0.1179 | 0.1314 | 0.1844 |

| Threads | Difference PyTorch − ORT | 95% CI | Speedup | Largest run-to-run range | Exceeds variation? |
|---|---|---|---|---|---|
| 1 | 0.345 ms | [0.342, 0.348] | **2.79×** | 0.017 ms | **Yes** (20× the range) |
| 14 | 0.529 ms | [0.521, 0.540] | **5.75×** | 0.052 ms | **Yes** (10× the range) |

![PyTorch vs ONNX Runtime](results/compare.png)

**ONNX Runtime is faster, and the difference is far larger than the run-to-run variation**: the CIs are far from 0, and the difference is 10–20× the widest spread of the round p50s, so the conclusion holds for this machine and setup. The tails also improve: PyTorch's p99 is about 1.1 ms in both settings, while ORT's p99 is 0.18–0.23 ms. But **how big the speedup is depends on the setup**: 2.8× with 1 thread and 5.8× with 14 threads, because extra threads make PyTorch slower at batch 1 (0.54 → 0.64 ms) while ORT uses them well (0.19 → 0.11 ms). Reporting a single number such as "ORT is 7× faster" (Lab 8, default threads, one run) without the thread count and spread would be misleading. This matches Lab 8 (0.094 vs 0.652 ms). Limits: one laptop, one model, batch 1, one day. The gain at large batches is smaller (3× in Lab 8 at batch 128), where the compute itself, not the per-call overhead, dominates.

## Conclusions

1. **Write the protocol first and report distributions.** Warm-up, fixed input, fixed threads and repeated rounds made the measurements stable (CV under 5%). Without warm-up, a single cold call (1.2 s, 2,000× p50) would dominate any average, and the cold start is a separate number worth reporting for scale-to-zero deployments.
2. **At batch 1 this model is overhead-bound, not compute- or memory-bound.** It uses under 2% of the CPU's compute peak, threads beyond 2 make it slower, and most of the 0.6 ms is per-call cost. Batching (8.8× throughput, compute-bound at batch 128) or a leaner runtime (ORT, 2.8–5.8× faster) attack that overhead. More threads or a faster CPU would not.
3. **The roofline explains the hardware limits:** matmul is compute-bound (56% of peak at n=2048), element-wise add is memory-bound (52% of DRAM bandwidth, or above the DRAM roof while it fits in cache), and the ridge at 18 FLOP/byte tells which side a workload is on.
4. **Energy numbers are estimates with large error bars**, because CodeCarbon on this laptop used a TDP constant, not a measured power. Even so, the comparison is robust: inference overtakes training after about 40,000 requests, so for a deployed model the efficiency of inference (batching, runtime, quantization from Lab 8) matters most for the carbon footprint.

## Files

- `protocol.md`: benchmark protocol (written before measuring).
- `src/`: `common.py`, `env_check.py`, `latency.py`, `throughput.py`, `threads.py`, `roofline.py`, `energy.py`, `compare.py`.
- `results/`: `env.json`, `latency.json/png`, `throughput.json/png`, `threads.json/png`, `roofline.json/png`, `energy.json`, `emissions.csv`, `compare.json/png`.
