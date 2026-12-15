# Lab 9 benchmark protocol (written before measuring)

Following the benchmark components checklist of Reddi Ch. 12.4 (task, model, data, metrics, harness, system under test, run rules).

| Item | Decision |
|---|---|
| **Goal / question** | How fast is single-sample inference of our Fashion-MNIST CNN on this laptop CPU, how does it scale with batch size and threads, and is ONNX Runtime really faster than PyTorch? |
| **Workload (task)** | Single-sample (batch 1) inference of a 1×28×28 Fashion-MNIST image. |
| **Model** | Lab 7 baseline `BigCNN`, 997,434 params, float32, test acc 0.9180 (`lab07/results/baseline.pt`). ONNX version: `lab08/results/baseline.onnx` (opset 17), checked equal to PyTorch within 1e-4 in Lab 8. |
| **Input data** | One fixed random tensor (seed 42), the same for every run. Values do not change the compute of a dense CNN, so real images are not needed for timing. Accuracy is not re-measured here (done in Labs 7–8). |
| **Metrics** | Latency per call in ms: p50, p95, p99 (also mean, std, min, max). Throughput in samples/s = batch / latency. Speedup = time(1 thread) / time(n threads). Achieved GFLOP/s and GB/s for the roofline part. Energy (kWh) and CO₂eq (g) from CodeCarbon. |
| **Harness** | `time.perf_counter()` around each single call, inside `torch.inference_mode()`; ONNX Runtime `session.run`. Python 3, scripts in `lab09/src/`. |
| **Warm-up** | 10 calls, timed but **not** included in the statistics (kept separately to show cold start). |
| **Repetitions** | 100 timed calls per configuration. For the comparison (Part 7) the 100-call measurement is repeated in 10 independent rounds, alternating the runtimes, to measure run-to-run variation. |
| **Seed** | 42 (`random`, `numpy`, `torch`). |
| **System under test** | Laptop CPU 13th Gen Intel Core i7-13650HX (Raptor Lake-HX, 6 P-cores + 8 E-cores = 14 cores / 20 threads, P-core turbo up to 4.9 GHz), 23.7 GB RAM, Windows 10, Python 3.11.8, torch 2.3.1+cpu, onnxruntime 1.18.0. CPU only, no GPU. Machine state saved in `results/env.json` (plugged in, CPU load 3.8% before start). |
| **Threads** | PyTorch default (14 = physical cores) unless the experiment varies it (Part 4: 1, 2, 4, 8, max = 20 logical). ONNX Runtime given the same intra-op thread count as PyTorch in Part 7. |
| **Controlled conditions** | Laptop plugged in (checked by `env_check.py`), Windows power mode "Best performance", all other apps closed (browser, Teams, OneDrive sync, antivirus scan), CPU load < 15% before starting, nothing touched during the run, same room temperature. One script at a time. |
| **Run rules** | Protocol fixed before the first measurement. Every number comes from a script and is saved to `lab09/results/*.json`. No result is dropped; outliers are reported (that is what p99 is for). |
| **Reporting** | Percentiles, not a single run. Plots: latency histogram, throughput vs batch, speedup vs ideal, roofline. Comparison reported with run-to-run spread and a 95% confidence interval. |
| **Known limitations** | Laptop CPU has turbo boost and P-cores/E-cores, so the clock changes with temperature and load; Windows background tasks can add spikes; `perf_counter` overhead (~µs) is small but not zero at ~0.1 ms latencies. CodeCarbon on Windows estimates CPU power from TDP unless a power meter is available. |
