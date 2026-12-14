# Lab 6: Training pipelines and project proposal

## Goal
The goal of this lab was to turn the Lab 3 training code into a reproducible pipeline driven by one YAML config, with MLflow experiment tracking and resumable checkpoints. I then profiled training, studied the effect of worker count, batch size, learning-rate schedules and optimizers, tested gradient accumulation and checkpoint resuming, and wrote an individual project proposal.

## Method
- The pipeline is driven by one YAML file (lab06/config.yaml) holding seed, model, data, optimizer, scheduler and accumulation settings. Seed 42 is used for Python, NumPy and PyTorch, and each epoch's shuffle is seeded with 42 plus the epoch number.
- Model: [[best Lab 3 model]], chosen because it had the best test accuracy in Lab 3 ([[Lab 3 test accuracy]]). Data: Fashion-MNIST, split 55k train, 5k validation, 10k test.
- MLflow logs parameters, per-epoch metrics (train loss, validation accuracy, learning rate, throughput) and artifacts (checkpoint, tables, plots) for every run, in a local store.
- A checkpoint is saved after every epoch with the model, optimizer, scheduler, history and random state.
- Profiling: torch.profiler with labelled regions for data loading, forward pass, backward pass and optimizer step over one epoch (batch 128, 5 warm-up steps excluded), cross-checked with wall-clock timers.
- Workers study: num_workers 0, 1, 2, 4, 8 with persistent workers and a warm-up pass, measuring data-only and full-epoch throughput.
- Batch-size study: 32, 64, 128, 256, 512 for 5 epochs with learning rate 1e-3 for every size. Memory is the peak resident memory of the Python process, so it includes Python and PyTorch themselves.
- Schedules and optimizers: Adam (lr 1e-3) with constant rate, StepLR (halved every 3 epochs), CosineAnnealingLR and ReduceLROnPlateau (factor 0.5, patience 1), plus SGD with momentum 0.9 (lr 0.01, not tuned), 10 epochs each. All runs use one seed.
- Gradient accumulation: batch 64 with 4 accumulation steps compared with batch 256, loss divided by 4.
- Resume: training stopped after epoch 3 and continued from the checkpoint to epoch 6, compared with an uninterrupted 6-epoch run.
- All runs were on CPU ([[number]] cores).

## Results

### 1. Main training run (Adam, lr 1e-3, batch 128, 5 epochs)
| Epoch | Train loss | Validation acc. | Time (s) | Samples/s |
|---|---|---|---|---|
| 1 | 0.5279 | 0.8400 | 106.6 | 516 |
| 2 | 0.3513 | 0.8784 | 111.4 | 494 |
| 3 | 0.3078 | 0.8862 | 109.0 | 504 |
| 4 | 0.2838 | 0.8934 | 103.4 | 532 |
| 5 | 0.2652 | 0.8982 | 105.1 | 523 |

Final test accuracy: [[value from the train run]]. This run used num_workers 0.

### 2. Profile of one epoch
| Phase | Share of time (profiler) | Share of time (wall clock) |
|---|---|---|
| Data loading | [[%]] | [[%]] |
| Forward pass | [[%]] | [[%]] |
| Backward pass | [[%]] | [[%]] |
| Optimizer step | [[%]] | [[%]] |

### 3. Number of workers
| num_workers | Data-only (s) | Data-only samples/s | Full epoch (s) | Full-epoch samples/s |
|---|---|---|---|---|
| 0 | 31.47 | 1748 | 103.87 | 529 |
| 1 | 31.78 | 1731 | 83.27 | 660 |
| 2 | 20.09 | 2738 | 42.94 | 1281 |
| 4 | 14.05 | 3914 | 43.54 | 1263 |
| 8 | 11.44 | 4806 | 42.90 | 1282 |

![Workers](results/workers.png)

Bottleneck: with 0 or 1 workers the epoch is limited by data loading. Going from 0 to 2 workers made the epoch 2.4 times faster (103.9 s to 42.9 s). From 2 workers upward the full-epoch throughput stays flat at about 1280 samples/s, even though data-only throughput keeps rising to 4806 samples/s at 8 workers. At that point the model computation on the CPU is the limit, not the data loader. I could not fully explain why the 0-worker epoch (103.9 s) is longer than data-only time (31.5 s) plus the roughly 43 s compute floor; running loading and computation in one process on the same cores may be a reason, but I did not test it.

### 4. Batch size (5 epochs)
| Batch size | Samples/s | Peak memory (MiB) | Validation acc. | Test acc. |
|---|---|---|---|---|
| 32 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| 64 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| 128 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| 256 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| 512 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |

### 5. Schedules and optimizers (10 epochs)
| Run | Best val. acc. | Final val. acc. | Final train loss | Test acc. |
|---|---|---|---|---|
| Adam, constant | 0.9128 | 0.9128 | 0.2105 | 0.9033 |
| Adam, StepLR | 0.9062 | 0.9022 | 0.2213 | 0.9003 |
| Adam, CosineAnnealingLR | 0.9078 | 0.9078 | 0.2160 | 0.9020 |
| Adam, ReduceLROnPlateau | 0.9128 | 0.9128 | 0.2105 | 0.9033 |
| SGD + momentum, constant | 0.9032 | 0.9018 | 0.2218 | 0.9079 |

![Scheduler curves](results/scheduler_curves.png)

Adam with constant rate and with ReduceLROnPlateau gave identical results, which suggests the plateau scheduler never reduced the learning rate during these 10 epochs ([[confirm from the lr metric in MLflow]]). All runs are within about 0.7 points of each other on validation and 0.8 points on test, with a single seed and 5,000 validation images, so these differences are small and I do not treat them as clear evidence that one setting is better. SGD had the highest test accuracy but not the highest validation accuracy, and its learning rate was not tuned.

### 6. Gradient accumulation
| | Batch 256 | Batch 64 x 4 |
|---|---|---|
| Final training loss | [[ ]] | [[ ]] |
| Test accuracy | [[ ]] | [[ ]] |
| Throughput (samples/s) | [[ ]] | [[ ]] |

![Accumulation](results/accumulation.png)

### 7. Interrupt and resume
Training was stopped after epoch 3 and resumed from the checkpoint. The maximum difference in training loss between the resumed and the uninterrupted run was [[value]].

![Resume](results/resume.png)

### 8. MLflow
All runs are logged in the lab06 experiment (screenshot: results/mlflow_runs.png).

## Three conclusions
1. The worker study shows that data loading limited training with 0 or 1 workers, and that 2 workers were enough to remove that bottleneck here. After that the epoch time stayed near 43 s, so the model computation was the limit. [[Add the profile result: which phase took the largest share.]]
2. Among the schedules and optimizers, differences were small (about 0.5 points on validation), with one seed and a 5,000-image validation set, so I cannot rank them reliably. The constant Adam rate did as well as the schedules over 10 epochs, probably because training was short. [[Add the batch-size finding: how throughput, memory and accuracy changed.]]
3. [[Accumulation: did batch 64 x 4 match batch 256? Resume: did the resumed curve continue smoothly, with what maximum difference?]]

## Project proposal
The one-page proposal is in lab06/proposal.md.