# Lab 10: Deployment and MLOps

## Goal
Turn the Fashion-MNIST CNN from Labs 7–9 into a validated FastAPI inference service. Test it with unit, API and regression tests and run those tests in GitHub Actions on every push. Load-test it at increasing concurrency and compare online latency with the Lab 9 offline numbers. Add request logging, drift detection with alerts, a retraining policy and an analysis of hidden technical debt.

## Method
- **Model artifact (Part 1):** the Lab 7 baseline `BigCNN` (997,434 params, fp32, 3,899.8 KB, sha256 `6aef7db6aceb`), copied to `lab10/model/model.pt` by `make_artifacts.py`. Its test accuracy is 0.9180, the same as Lab 8, and 0.9270 on the fixed 1000 images. I chose fp32 over the Lab 8 pruned + int8 model: it is the most accurate of the plain models, it loads with a plain `load_state_dict` in the service and in CI, and Lab 9 showed batch-1 latency is dominated by overhead, not by the model. `make_artifacts.py` also saves 1000 fixed test images (seed 42) and a drift reference: per-image pixel mean and std of 5000 *training* images from the Lab 7 split. With these files in the repo, CI needs neither torchvision nor the dataset.
- **Schemas:** input `{"image": 28×28 list}`, grayscale float32 with values in [0, 1] (raw / 255). The service applies the training standardisation (0.2860 / 0.3530) itself. Output: `prediction`, `label`, `confidence`, 10 `probabilities` (softmax, sum 1), `latency_ms`.
- **Service (Part 2, `src/app.py`):** FastAPI + uvicorn, 1 worker. The model is loaded once in the `lifespan` startup hook. `GET /health` returns the model hash, parameter count and load count. `POST /predict` validates shape (28×28, no ragged rows), finite values and range [0, 1]. Schema errors and malformed or non-JSON bodies both return **400** with a readable message (FastAPI's default 422 was replaced by a handler). PyTorch runs on 1 thread, because in Lab 9 batch-1 latency was the same at 1 and 14 threads, and concurrent requests would otherwise oversubscribe the cores.
- **Tests (Part 3, `tests/`, pytest):** 16 preprocessing unit tests (shapes, ragged rows, range, NaN/Inf, normalisation, tensor shape, hash). 10 API tests with `TestClient` (health, valid prediction, determinism, four kinds of 400, model loaded once, every request logged). 2 regression tests: accuracy on the fixed 1000 images ≥ **0.898** (= Lab 8 accuracy 0.918 − 0.02), and the API gives the same class as the model called directly. 5 monitoring tests (no drift on a reference sample, drift on shifted inputs, PSI = 0 for identical data, both retraining rules).
- **Load test (Part 4):** closed loop. N users send real test images back-to-back with no think time, at N = 1, 10, 50, 100, for 30 s each, discarding the first 3 s. **Locust could not run on the laptop:** Windows Smart App Control (Application Control policy) blocks the DLL of gevent, which Locust depends on. I did not disable the protection. Instead, (a) on the laptop, `loadtest_threads.py` produces the same measurement with one thread and one keep-alive `requests` session per user; (b) Locust itself (`locustfile.py` + `loadtest.py`) runs in a second GitHub Actions job on Linux, at 20 s per level, and uploads its table as an artifact. Percentiles are computed from the raw, unrounded response times, because Locust's CSV rounds to whole milliseconds. Server-side latency (validation + preprocessing + model) comes from the request log.
- **CI (Part 5, `.github/workflows/lab10-ci.yml`):** on every push: Ubuntu, Python 3.11, torch 2.3.1 CPU, the pinned versions from the local .venv (`lab10/requirements-ci.txt`), then `pytest lab10/tests -v`. A second job runs Locust after the tests pass. It is `continue-on-error`, so a problem in it cannot turn the test result red.
- **Monitoring (Part 6):** every request, including rejected ones, is appended to `logs/requests.jsonl` with time (UTC), status, a 16-hex sha256 of the input, prediction, confidence, latency and two summary features (pixel mean and std). `monitor.py` compares the last 300 successful requests with the training reference using a two-sample KS test (`scipy.stats.ks_2samp`) and PSI (10 bins at the reference deciles) on both features. It raises an alert if p < 0.01 or PSI > 0.2 for either feature, written as a `WARNING DRIFT ALERT` line to `logs/monitor.log`. `drift_demo.py` sends 7 simulated days of 300 requests through the real app and request log.

## Results

### Service check (smoke test against the running server)
`/health` → 200, `load_count 1`, `torch_threads 1`. A Sneaker image was predicted as Sneaker (confidence 0.870). Wrong shape, out of range, missing `image` field and non-JSON body all returned 400 with a clear message. The first request took 14.8 ms: the first inference after startup is slow, as in Lab 9.

### Tests
33 passed locally in about 3 s (Python 3.11.8, Windows).

### Load test (laptop, threaded generator, 1 uvicorn worker, 0 failures in 76,529 requests)

| Users | Requests | Req/s | p50 (ms) | p95 (ms) | p99 (ms) | Server p50 (ms) | Server p99 (ms) | p50 / offline p50 |
|---|---|---|---|---|---|---|---|---|
| 1 | 7,571 | 280.4 | 2.35 | 7.83 | 9.19 | 0.80 | 3.86 | 4.0× |
| 10 | 22,706 | 841.0 | 11.63 | 15.67 | 28.39 | 3.76 | 15.07 | 19.9× |
| 50 | 23,974 | 887.9 | 55.52 | 76.36 | 89.88 | 5.57 | 13.96 | 94.9× |
| 100 | 22,278 | 825.1 | 118.31 | 149.78 | 158.94 | 5.44 | 10.73 | 202.2× |
| Lab 9 offline (model only, batch 1) | | | 0.585 | 0.674 | 0.707 | | | 1.0× |

This is the second run (10 Dec, about 00:30); its files are in `results/loadtest.*`. A first run on 8 Dec, with the same code and settings, was clearly slower: 1 user p50 3.82 ms, ceiling about 500 req/s, 100 users p50 208 ms (6,768 / 13,294 / 13,708 / 12,545 requests at 250.7 / 492.4 / 507.7 / 464.6 req/s). The difference between the two runs (1.7× in throughput) is larger than any effect inside one run. I did not record why; laptop power state and background load are the likely causes, as in Labs 7–9. The shape is the same in both runs: throughput is flat from 10 users on, and latency grows with the queue.

![Online latency vs concurrency](results/loadtest.png)

Locust in GitHub Actions (Linux runner, 20 s per level):

| Users | Requests | Failures | Req/s | p50 (ms) | p95 (ms) | p99 (ms) | Server p50 (ms) | Server p99 (ms) | p50 / offline p50 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8,139 | 0 | 428.1 | 2.25 | 2.52 | 2.78 | 0.85 | 1.07 | 3.8× |
| 10 | 9,840 | 0 | 517.5 | 18.66 | 25.58 | 29.02 | 8.89 | 16.05 | 31.9× |
| 50 | 9,101 | 0 | 478.5 | 101.19 | 133.80 | 163.86 | 26.52 | 56.38 | 173.0× |
| 100 | 8,659 | 0 | 455.0 | 213.64 | 265.91 | 291.19 | 27.96 | 70.41 | 365.2× |

Raw Locust CSVs: `results/locust_u*.csv`. Locust on a different machine gave the same picture as the laptop: a throughput ceiling for one uvicorn worker (about 450–520 req/s here), and p50 rising roughly linearly with users from 10 on (Little's law: 100 / 455 = 220 ms vs 214 ms measured). At 1 user it matched the laptop's second run (2.25 vs 2.35 ms p50). The runner's ceiling (about 450–520 req/s) was close to the laptop's first run and below its second. Client and server shared the runner's CPU in both setups.

Notes: the server CPU column of the laptop runs read 0 because of a measurement bug (on Windows the venv `python.exe` is a launcher, and the real server is its child process), so it is left out. The load generator used 28–74% of one core, so the client was not the bottleneck.

### CI
| Run | Commit | Change | Result |
|---|---|---|---|
| #1 | 2a0108b | first push, `requirements-ci.txt` placed at the repo root by mistake | failed at install (file not found) |
| #2 | 5a2d0a5 | Lab 10 code | **passed** (tests 43 s; whole run 3 min 16 s with Locust) |
| #3 | 0470a9c | `regression_margin` set to −0.05 → threshold 0.968 | **failed on purpose**: `test_accuracy_on_fixed_1000`, accuracy 0.927 < 0.968 (the commit message wrongly repeats "restore regression threshold") |
| #4 | 2e94b4d | margin restored to 0.02 | **passed** (3 min 8 s) |

![CI runs: #2 green, #3 red on purpose, #4 green](results/ci_runs.png)

![Passing run](results/ci_pass.png)

![Deliberately failing run](results/ci_fail.png)

### Drift demonstration (300 requests per simulated day)

| Day | Traffic | Accuracy | KS p (mean) | PSI (mean) | KS p (std) | PSI (std) | Drift alert | Retrain |
|---|---|---|---|---|---|---|---|---|
| 1 | normal | 0.923 | 0.901 | 0.036 | 0.376 | 0.028 | no | no |
| 2 | normal | 0.947 | 0.977 | 0.026 | 0.907 | 0.009 | no | no |
| 3 | lighting change +0.3 | 0.743 | 1.35e-157 | 5.964 | 4.7e-52 | 3.084 | YES | **YES** (accuracy −0.175) |
| 4 | normal | 0.927 | 0.251 | 0.033 | 0.601 | 0.013 | no | no |
| 5 | dimmer camera ×0.8 | 0.937 | 1.33e-10 | 0.416 | 5.68e-40 | 2.451 | YES | no (streak 1/3) |
| 6 | dimmer camera ×0.8 | 0.930 | 1.04e-07 | 0.345 | 1.07e-41 | 2.479 | YES | no (streak 2/3) |
| 7 | dimmer camera ×0.8 | 0.930 | 5.15e-07 | 0.275 | 1.48e-39 | 2.425 | YES | **YES** (3 consecutive days) |

Extract from `logs/monitor.log`:
```
2026-12-09 23:46:22,793 WARNING DRIFT ALERT [day 3: lighting change +0.3] window=300 mean: KS=0.7398 p=1.35e-157 PSI=5.9641; std: KS=0.4475 p=4.7e-52 PSI=3.0844
2026-12-09 23:46:22,794 WARNING [day 3] accuracy=0.7433 -> RETRAIN TRIGGERED: accuracy 0.7433 is 0.1747 below reference 0.9180 (> 0.05)
2026-12-09 23:46:24,096 WARNING DRIFT ALERT [day 5: dimmer camera x0.8] window=300 mean: KS=0.2021 p=1.33e-10 PSI=0.4165; std: KS=0.3937 p=5.68e-40 PSI=2.4512
2026-12-09 23:46:25,410 WARNING DRIFT ALERT [day 7: dimmer camera x0.8] window=300 mean: KS=0.1627 p=5.15e-07 PSI=0.2746; std: KS=0.3917 p=1.48e-39 PSI=2.4255
2026-12-09 23:46:25,410 WARNING [day 7] accuracy=0.9300 -> RETRAIN TRIGGERED: drift alert on 3 consecutive days (>= 3)
```
On normal days, every p-value was ≥ 0.25 and every PSI ≤ 0.036, far from the thresholds, so there were no false alarms in 3 normal days.

### Retraining policy
1. **Daily drift check.** Once a day, run `monitor.py` on that day's requests (at least 300). A drift alert means KS p < 0.01 **or** PSI > 0.2 on the pixel-mean or pixel-std feature. Each alert is logged as a WARNING. A single alert does not retrain; it notifies the owner, who checks for a client or camera change.
2. **Retrain when the drift alert fires on 3 consecutive days**, because the shift is persistent rather than a one-day glitch. Retrain on the old training data plus recent, labelled production images.
3. **Retrain at once when accuracy on labelled production samples drops by more than 5 points** (absolute) below the reference 0.918, i.e. below 0.868. This rule needs a small daily labelled sample (for example 100 images labelled by a person), because the service never sees true labels.
4. **Release gate:** a retrained model replaces `model.pt` only if CI passes, including the regression test on the fixed 1000 images (≥ 0.898), and its accuracy on recent labelled data is at least that of the current model. The drift reference is then rebuilt from the new training data.

The demo exercised both rules. Day 3 triggered at once through the accuracy rule (0.743). Days 5–7 triggered through the 3-day rule, **although accuracy did not drop** (0.930–0.937): the model is robust to 20% dimming. So the drift rule alone would have caused an unnecessary retrain here, which is why rule 1 asks for a human check first and why the accuracy rule is the stronger signal when labels exist.

### Hidden technical debt
1. **Training–serving skew through copied code and constants.** The model class `BigCNN` now exists in four copies (lab07, lab08, lab09, lab10/src/model_def.py). The normalisation constants 0.2860/0.3530 are typed separately in `config.json` and in the training transforms. Nothing checks that they still match. If training changes the architecture or the normalisation, the service either fails to load the weights or, worse, loads them and silently predicts on wrongly scaled inputs. The regression test catches the second case only because the fixed images go through the service's own preprocessing. *Fix:* one shared package for model and preprocessing, and save the normalisation values inside the model artifact.
2. **Monitoring blind spots and a missing feedback loop.** Drift is measured on two summary statistics only. The demo shows they over-react (dimming raised alerts without any accuracy loss) and they can also miss real changes: a new clothing style, flipped or rotated images, or a different class mix keep the pixel mean and std the same and would not raise any alert. The accuracy rule needs labels, but there is no labelling pipeline, so in practice it never fires. *Fix:* also monitor the prediction distribution and the confidence (both are already logged), and set up a small human-labelled sample each day.

Smaller debts: the model artifact is a 3.9 MB binary in Git with no registry or lineage (which data and commit produced it); the reference set and the fixed test set were generated once on the laptop; and the CI pins are copied by hand from the .venv.

## Individual project milestone: deployed prototype
`project/src/serve.py` serves the lead-scoring gradient-boosting pipeline from Lab 8 (351 KB, test PR-AUC 0.434, lift 3.08 in the top 20%) with the same pattern as this lab. The model is loaded once at startup. Pydantic validates every raw client field: category values, numeric ranges, no missing fields. Unknown fields are rejected, so a request that contains the leaky `duration` field gets a 400. `contacted_before` is derived in the service, and preprocessing runs inside the saved pipeline. `/predict` returns a score and a `call` decision at the max-F1 validation threshold (0.6201). `/predict_batch` ranks up to 1000 leads. Every request is logged.

| Request | Result |
|---|---|
| `/health` | 200, gradient_boosting, 351 KB, threshold 0.6201 |
| New client (never contacted) | score 0.408, call = no, 23.7 ms (first request) |
| Same client, previous campaign = success | score 0.901, call = yes, 7.5 ms |
| Request with `duration` | 400 "Extra inputs are not permitted" |
| Unknown job value | 400, lists the allowed values |

Both requests met the project's budgets (≤ 50 ms, ≤ 5 MB). The scores come from a model trained with balanced class weights, so they rank leads well but are not calibrated probabilities. `project/tests/test_serve.py` adds 9 API tests (all passed). They run locally; the CI workflow runs only `lab10/tests`, and the project tests skip themselves when no trained model is present.

## Conclusions
1. **In a real service, the model is the smallest part of the latency.** Offline, my CNN needs 0.585 ms per image (Lab 9). Through the API with one user, a request took 2.35 ms (3.82 ms in the first run), and only 0.80 ms of that was spent inside the server. The rest is HTTP, JSON parsing and the client. Under load, one uvicorn worker reached its limit at about 840–890 requests/s from 10 users on. Adding users after that only made the queue longer: at 100 users the p50 was 118 ms, which matches Little's law (100 / 825 = 121 ms). To serve more traffic, I would add workers or batch requests rather than make the model faster.
2. **Automated tests make every change safe to check.** My 33 tests cover input validation, the API, request logging and the model's accuracy, and GitHub Actions runs them on every push. When I raised the accuracy threshold on purpose, CI failed on exactly the regression test (run #3). When I restored it, CI passed again (run #4). A broken model would therefore be caught before deployment, not by users.
3. **Detecting drift is not the same as detecting a problem.** The KS + PSI check found both simulated shifts on the first day and gave no false alarm on normal days. But only the lighting change hurt the model (accuracy 0.743). The dimmer camera triggered alerts for three days while accuracy stayed at 0.93. That is why my retraining policy uses two rules: drift that lasts 3 days, or a measured accuracy drop of more than 5 points.

Limitations: two runs per level on one laptop, with a large difference between them, a 1-worker server, a client on the same machine as the server, and simulated drift instead of real production traffic.
