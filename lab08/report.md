# Lab 8: Quantization and Export

## 1. Goal
Quantize weights by hand at several bit widths, apply dynamic and static
post-training quantization, export to ONNX and check agreement, combine
quantization with pruning and distillation, and choose a variant for each
deployment platform. I also committed the project baseline.

## 2. Method
- **Manual quantization:** symmetric, zero-point 0, scale = max|W| / qmax
  (qmax = 127, 7, 1 for 8, 4, 2 bits). q = round(W / scale), clipped, and
  mapped back as q * scale. Tensors: fc1.weight (320x3136) and conv2.weight
  (64x32x3x3) of the Lab 7 baseline. Per-tensor uses one scale. Per-channel
  uses one scale per output row or filter. Error is the MSE.
- **Backend:** qnnpack (Apple Silicon). fbgemm is for Intel/AMD.
- **Dynamic quantization:** int8 weights for Linear layers only.
- **Static quantization:** int8 weights and activations, calibrated on 500
  random training images (seed 42). The convolutions are quantized too.
- **Calibration experiment:** the baseline again, calibrated on 500 images of
  class 0 only.
- **Models:** baseline CNN (1,025,866 params), pruned (global 90%, after
  fine-tuning), distilled student (103,018 params), each with dynamic and
  static quantization.
- **ONNX:** torch.onnx.export, opset 17, ONNX Runtime 1.18.0 (CPU, 1 thread).
  Outputs compared on 256 test images.
- **Latency:** one thread, eval, no_grad, median of 100 runs (batch 1) and 20
  runs (batch 128) after 3 warm-ups. Size is the saved state_dict file, and
  also zip-compressed.
- **Limits:** one run per variant on a laptop. Batch-128 float latency
  varied by about 30% between two identical-shape models (53.9 and 41.2 ms),
  so speed ratios are approximate.

## 3. Results

**Manual quantization error (MSE)**

| Tensor | Bits | Per-tensor | Per-channel | Relative MSE (per-tensor) |
|---|---|---|---|---|
| fc1.weight | 8 | 6.91e-07 | 1.41e-07 | 7.5e-04 |
| fc1.weight | 4 | 1.91e-04 | 4.66e-05 | 0.207 |
| fc1.weight | 2 | 9.17e-04 | 7.85e-04 | 0.993 |
| conv2.weight | 8 | 1.24e-06 | 3.23e-07 | 2.8e-04 |
| conv2.weight | 4 | 4.04e-04 | 1.08e-04 | 0.090 |
| conv2.weight | 2 | 4.42e-03 | 3.29e-03 | 0.985 |

Worked example (8-bit, per-tensor, fc1): scale = 0.00384941. The weight
-0.085879 maps to q = -22 and back to -0.084687 (error 1.2e-03).

**Variant comparison** (backend qnnpack)

| Variant | Size (KB) | Zip (KB) | Test acc | Latency b1 (ms) | Latency b128 (ms) |
|---|---|---|---|---|---|
| Baseline float32 | 4,009.9 | 3,720.4 | 0.9138 | 0.3703 | 53.88 |
| Baseline + dynamic int8 | 1,061.9 | 759.4 | 0.9142 | 1.0371 | 45.78 |
| Baseline + static int8 | 1,008.8 | 705.6 | 0.9143 | 1.3003 | 28.64 |
| Pruned (global 90%) | 4,009.9 | 722.3 | 0.9234 | 0.3966 | 41.22 |
| Pruned + dynamic int8 | 1,061.9 | 201.9 | 0.9234 | 1.0337 | 46.01 |
| Pruned + static int8 | 1,008.8 | 175.0 | 0.9247 | 1.3003 | 28.07 |
| Distilled student | 405.1 | 375.9 | 0.9052 | 0.1291 | 8.39 |
| Student + dynamic int8 | 108.7 | 81.8 | 0.9055 | 0.5534 | 9.24 |
| Student + static int8 | 106.9 | 78.1 | 0.9052 | 0.8882 | 4.14 |

![variants](results/variants_plot.png)

**Calibration experiment (baseline, static int8)**

| Calibration data | Test accuracy |
|---|---|
| 500 random training images | 0.9143 |
| 500 images of class 0 only | 0.9144 |

In this test, unrepresentative calibration data did not change accuracy.
The reason calibration data should match real data is that the activation
ranges (scales) are fixed from it. Inputs outside those ranges would be
clipped, and a very wide range would waste resolution. My result shows that
8-bit quantization of this model was not sensitive to it.

**ONNX validation (baseline)**

| Check | Result |
|---|---|
| Max abs difference, 256 test images | 8.6e-06 (below 1e-4) |
| Test accuracy, ONNX vs PyTorch | 0.9138 vs 0.9138 |
| Latency batch 1, ONNX Runtime vs PyTorch | 0.331 vs 0.372 ms |
| Latency batch 128, ONNX Runtime vs PyTorch | 29.88 vs 41.10 ms |
| ONNX file size | 4,008.7 KB |

**Deployment choice** (Lab 1 budgets, laptop measurements)

| Platform | Chosen variant | Reason |
|---|---|---|
| Cloud (<=100 ms, <=500 MB) | Pruned + static int8 | all variants pass, so accuracy decides: 0.9247 and 28.1 ms at batch 128 |
| Edge (<=50 ms, <=50 MB) | Pruned + static int8 | same reasoning, 1,008.8 KB |
| Mobile (<=20 ms, <=10 MB) | Distilled student + static int8 | 106.9 KB, 0.9052, 0.89 ms at batch 1, 4.14 ms at batch 128, least compute |
| TinyML (<=10 ms, <=100 KB) | none qualifies | the smallest model is 106.9 KB, over 100 KB; its RAM and a microcontroller runtime were not tested |

The pruned model's accuracy edge is partly due to its 3 extra fine-tuning
epochs, so it is not a pure effect of pruning.

**Project milestone:** the Lab 4 pipeline reran from project/ with the
identical processed-data SHA256, and the baseline MLP (2x512, 318,465
parameters) reached test accuracy 0.8417, F1 0.7027 and ROC-AUC 0.9151
(threshold 0.35 chosen on validation), with a male-minus-female TPR gap of
0.093. See project/results/metrics.json.

## 4. Three conclusions
1. Error grew very fast as bits dropped, and per-channel scaling reduced it.
   For fc1 the per-tensor MSE rose from 6.9e-07 at 8 bits to 1.9e-04 at 4
   bits (about 277x) and 9.2e-04 at 2 bits, where the relative error of 0.99
   means the tensor is almost no better than zeros. Per-channel scaling cut
   the error by 4.9x at 8 bits and 4.1x at 4 bits, but only 1.2x at 2 bits.

2. Quantization gave a real size reduction and a speed gain only in some
   cases. Static int8 made the files about 4x smaller (4,009.9 to 1,008.8
   KB) with accuracy unchanged (0.9143 vs 0.9138), and it was faster at
   batch 128 (28.6 vs 53.9 ms, though my float timings varied by about
   30%). At batch 1 every quantized model was slower (baseline 0.37 ms to
   1.30 ms), probably because of conversion overhead and weak kernels on
   this CPU. Calibrating on one class only changed nothing (0.9144 vs
   0.9143), so my experiment did not show why representative calibration
   data matters, even though it should in theory.

3. ONNX export was exact and slightly faster, and the best variant depends
   on the platform. ONNX outputs differed from PyTorch by at most 8.6e-06,
   with identical accuracy (0.9138), and ONNX Runtime took 0.331 ms vs
   0.372 ms at batch 1. For Cloud and Edge I would choose pruned + static
   int8 (0.9247), for Mobile the distilled student + static int8 (106.9 KB,
   0.9052). No variant meets the 100 KB TinyML limit, because the smallest
   is 106.9 KB.