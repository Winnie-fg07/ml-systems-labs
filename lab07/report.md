# Lab 7: Compression: pruning and distillation

## Goal
The goal of this lab was to compress a Fashion-MNIST CNN with magnitude pruning (unstructured and structured) and with knowledge distillation, and to check whether smaller on paper means faster or cheaper in practice, by measuring accuracy, size, latency and compute.

## Method
- Baseline: CNN with 2 conv layers (32 and 64 filters) and 2 linear layers (320 hidden units), 1,025,866 parameters. Trained with Adam, lr 1e-3, batch 128, seed 42. Data: Fashion-MNIST, 55k train, 5k validation, 10k test. All accuracies are on the test set.
- Unstructured pruning: weights of all four layers are ranked by absolute value and the smallest are masked at sparsities 0, 0.25, 0.5, 0.75, 0.9 and 0.95, either globally (one threshold for all layers) or layer-wise (same sparsity in every layer). Biases are not pruned. Each model starts from the trained baseline, is pruned once, then fine-tuned for 3 epochs with the mask fixed (re-applied after every optimizer step).
- Structured pruning: whole filters are removed from both conv layers by L2 norm (10%, 25%, 50%). The network is rebuilt with fewer channels (including the matching input channels of conv2 and the matching columns of fc1), then fine-tuned for 3 epochs.
- Size: baseline size is the saved state dict. For sparse models I compare dense, CSR (value plus index per nonzero) and zip-compressed dense, all in the same npz container.
- Latency: median of 100 runs at batch 1 and 20 runs at batch 128 after warm-up, on CPU. I also timed the first linear layer alone as a dense and as a CSR matrix product.
- Compute: multiply-accumulates (MACs) counted with thop.
- Energy: the codecarbon measurement returned no value on this machine, so energy was not measured. Latency and MACs are used as proxies.
- Distillation: the teacher is the baseline. The student has 2 conv layers (16 and 32 filters) and 64 hidden units, 105,866 parameters. Loss = 0.5 * CE + 0.5 * T^2 * KL with T = 4. I used the standard form with the teacher distribution as the target of the KL term (the lab writes the arguments the other way round). Plain and distilled students share the same initial weights and data order. [[Number of seeds and epochs actually run]].

## Results

### 1. Baseline
| Params | Size (KB) | MACs (M) | Test acc. | Latency b1 (ms) | Latency b128 (ms) |
|---|---|---|---|---|---|
| 1,025,866 | 4009.9 | 4.845 | 0.8477 | 2.77 | 75.95 |

### 2. Unstructured pruning (test accuracy)
| Sparsity | Global, after fine-tune | Layer-wise, after fine-tune | Global, before fine-tune | Layer-wise, before fine-tune |
|---|---|---|---|---|
| 0 | 0.8499 | 0.8499 | 0.8477 | 0.8477 |
| 0.25 | 0.8520 | 0.8489 | 0.8471 | 0.8415 |
| 0.5 | 0.8499 | 0.8457 | 0.8460 | 0.7979 |
| 0.75 | 0.8581 | 0.8404 | 0.8407 | 0.5220 |
| 0.9 | 0.8602 | 0.7843 | 0.8146 | 0.2529 |
| 0.95 | 0.8575 | 0.6964 | 0.7354 | 0.1667 |

Layer-wise sparsity produced by global pruning: at 0.9 it was conv1 3%, conv2 37%, fc1 91%, fc2 38%. At 0.95 it was conv1 3%, conv2 46%, fc1 96%, fc2 47%.

### 3. Structured pruning
| Filters removed | Conv channels | Params | Acc. before fine-tune | Acc. after | Size (KB) | MACs (M) | Latency b1 (ms) | Latency b128 (ms) |
|---|---|---|---|---|---|---|---|---|
| 0% (baseline) | 32 / 64 | 1,025,866 | n/a | 0.8477 | 4009.9 | 4.845 | 2.77 | 75.95 |
| 10% | 29 / 58 | 928,456 | 0.8327 | 0.8490 | 3629.5 | 4.084 | 2.83 | 74.64 |
| 25% | 24 / 48 | 766,826 | 0.7846 | 0.8484 | 2998.1 | 2.957 | 2.90 | 59.37 |
| 50% | 16 / 32 | 510,090 | 0.7907 | 0.8452 | 1995.1 | 1.521 | 2.47 | 48.51 |

![Sparsity curves](results/sparsity_curves.png)

### 4. Size and latency of unstructured sparsity (global pruning)
| Sparsity | Dense (KB) | CSR (KB) | Zip-compressed dense (KB) | Latency b1 (ms) | Latency b128 (ms) | fc1 dense (us) | fc1 CSR (us) |
|---|---|---|---|---|---|---|---|
| 0 | 4009.2 | 8018.5 | 3708.2 | 2.80 | 75.62 | 40.9 | 2390.1 |
| 0.5 | 4009.2 | 4012.9 | 2252.4 | 4.00 | 93.80 | 77.9 | 1493.4 |
| 0.9 | 4009.2 | 808.4 | 710.0 | 2.62 | 71.00 | 91.5 | 567.6 |
| 0.95 | 4009.2 | 407.8 | 461.7 | 3.64 | 74.02 | 105.8 | 571.4 |

Dense storage never shrinks, because zeros still take 4 bytes each. CSR breaks even at about 50% sparsity (4012.9 KB against 4009.2 KB) and is 10 times smaller at 95%. Plain zip compression of the dense file is smaller than CSR at 0.9 (710.0 against 808.4 KB) and larger at 0.95.

**Why unstructured sparsity rarely speeds up dense CPU kernels:** a dense convolution or matrix multiplication kernel performs the same multiply-adds whether a weight is zero or not. The zeros sit inside a regular array and the kernel is not told to skip them, so the work and memory traffic stay the same. My measurements agree: batch-1 latency of the masked models ranged from 2.55 to 4.00 ms with no trend as sparsity rose, and the baseline was 2.77 ms. The timing noise is large: the same dense weights (sparsity 0) gave 40.9 us in one benchmark and 85.7 us in the other for fc1. A sparse CSR kernel can skip zeros, but it needs an index per value and irregular memory access. In my test the CSR product of fc1 was still slower than the dense one at 95% sparsity (571 against 106 us). Structured pruning is different because it changes tensor shapes, so the same dense kernels do less work.

### 5. Distillation
| Student | Params | Size (KB) | MACs (M) | Latency b1 (ms) | Latency b128 (ms) | Test acc. |
|---|---|---|---|---|---|---|
| Plain | 105,866 | 416.1 | 1.117 | 2.33 | 43.13 | 0.8248 |
| Distilled (T=4, alpha=0.5) | 105,866 | 416.1 | 1.117 | 2.44 | 46.66 | 0.8056 |

Teacher (baseline) test accuracy: 0.8477. [[Seeds run: this table has one seed (42), so no spread can be estimated. If you rerun with 3 seeds, replace it with mean and std.]] Size and compute are identical for both students because the architecture is the same. The latency differences (2.33 against 2.44 ms) are within the timing noise seen above.

### 6. Summary by efficiency pillar
| Model | Data | Model (params, size KB) | Compute (MACs M, latency b1 ms) | Energy | Test acc. |
|---|---|---|---|---|---|
| Baseline | 55k labels | 1,025,866 / 4009.9 | 4.845 / 2.77 | not measured | 0.8477 |
| Global pruning 90% | same + 3 fine-tune epochs | 102,970 non-zero / 808.4 (CSR) | 4.845 / 2.62 (dense kernels) | not measured | 0.8602 |
| Structured pruning 50% | same + 3 fine-tune epochs | 510,090 / 1995.1 | 1.521 / 2.47 | not measured | 0.8452 |
| Student, plain | 55k labels | 105,866 / 416.1 | 1.117 / 2.33 | not measured | 0.8248 |
| Student, distilled | labels + teacher soft labels | 105,866 / 416.1 | 1.117 / 2.44 | not measured | 0.8056 |

## Three conclusions
1. [[Your words. Facts: global pruning kept accuracy at 0.85 to 0.86 up to 95% sparsity after fine-tuning, while layer-wise fell to 0.78 at 90% and 0.70 at 95%. Global pruning removed almost nothing from conv1 (3%) but 91 to 96% of fc1, which holds most of the weights. The accuracy of pruned models above the baseline comes from the 3 extra fine-tune epochs: the sparsity-0 control reached 0.8499.]]
2. [[Your words. Facts: unstructured pruning did not change latency (2.55 to 4.00 ms against 2.77 ms) because dense kernels still do all the work, and sparse CSR was slower than dense even at 95% sparsity. Structured pruning at 50% cut MACs by 3.2 times and batch-128 latency by 36% (75.95 to 48.51 ms), but batch-1 latency only fell from 2.77 to 2.47 ms, which is close to the timing noise. The plain student has 10 times fewer parameters but only 16% lower batch-1 latency, so at batch 1 fixed overhead dominates.]]
3. [[Your words. Facts: the distilled student scored 0.8056 against 0.8248 for the plain student with one seed, so I cannot say the teacher helped here. A possible reason is that the teacher itself reached only 0.8477, but I did not test that. Best trade-off in the pillar table: [[your choice, justified with the table]].]]