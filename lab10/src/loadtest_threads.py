"""Load test WITHOUT Locust:  python lab10\\src\\loadtest_threads.py      (about 2.5 min)
Windows Application Control blocks gevent's DLL on this laptop, so Locust cannot run here.
This script does the same closed-loop test: N threads (= N concurrent users), each with its own
keep-alive HTTP session, post real test images to /predict back-to-back for 30 s (first 3 s = warm-up,
not counted). Levels 1, 10, 50, 100. Starts and stops the server itself (1 uvicorn worker, port 8000).
Writes lab10/results/loadtest.csv / loadtest.md / loadtest.png."""
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np
import pandas as pd
import psutil
import requests

from settings import CFG, p

LEVELS = [1, 10, 50, 100]
DURATION_S = float(os.environ.get("LOAD_DURATION_S", "30"))
WARMUP_S = 3.0
PORT = 8000
HOST = f"http://127.0.0.1:{PORT}"
RES = p("lab10", "results")
LOAD_LOG = p("lab10", "logs", "requests_load.jsonl")
OFF = CFG["lab9_offline_ms"]
os.makedirs(RES, exist_ok=True)
os.makedirs(os.path.dirname(LOAD_LOG), exist_ok=True)
if os.path.exists(LOAD_LOG):
    os.remove(LOAD_LOG)

_d = np.load(p(CFG["test_set"]))
PAYLOADS = [json.dumps({"image": (_d["x"][i] / 255.0).round(4).tolist()}) for i in range(100)]


def run_level(users):
    """Returns list of (start_time, latency_ms, ok) for every request, plus the measured window start."""
    out = []
    t_start = time.perf_counter()
    stop = t_start + DURATION_S

    def worker(seed):
        s = requests.Session()
        rnd = random.Random(seed)
        while True:
            t0 = time.perf_counter()
            if t0 >= stop:
                break
            try:
                r = s.post(HOST + "/predict", data=rnd.choice(PAYLOADS),
                           headers={"Content-Type": "application/json"}, timeout=30)
                ok = r.status_code == 200
            except requests.RequestException:
                ok = False
            out.append((t0, (time.perf_counter() - t0) * 1000, ok))

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(users)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out, t_start + WARMUP_S


def n_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def server_latencies(path, start):
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for i, line in enumerate(f) if i >= start]
    return np.array([r["latency_ms"] for r in recs if r["status"] == 200])


server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--app-dir", p("lab10", "src"),
                           "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
                          env=dict(os.environ, LAB10_LOG=LOAD_LOG))
rows = []
try:
    for _ in range(60):
        try:
            with urllib.request.urlopen(HOST + "/health", timeout=1) as r:
                print("server up:", json.loads(r.read()))
                break
        except Exception:
            time.sleep(1)
    else:
        raise SystemExit("server did not start in 60 s (is port 8000 already in use?)")
    sproc, cproc = psutil.Process(server.pid), psutil.Process()

    for u in LEVELS:
        print(f"\n=== {u} users, {DURATION_S:.0f} s ===", flush=True)
        start_line = n_lines(LOAD_LOG)
        sproc.cpu_percent(None); cproc.cpu_percent(None)
        res, measure_from = run_level(u)
        s_cpu, c_cpu = sproc.cpu_percent(None), cproc.cpu_percent(None)
        meas = [r for r in res if r[0] >= measure_from]
        lat = np.array([r[1] for r in meas if r[2]])
        fails = sum(1 for r in meas if not r[2])
        sl = server_latencies(LOAD_LOG, start_line)
        rows.append(dict(users=u, requests=len(meas), failures=fails,
                         rps=round(len(meas) / (DURATION_S - WARMUP_S), 1),
                         p50_ms=round(float(np.percentile(lat, 50)), 2), p95_ms=round(float(np.percentile(lat, 95)), 2),
                         p99_ms=round(float(np.percentile(lat, 99)), 2),
                         server_p50_ms=round(float(np.percentile(sl, 50)), 3),
                         server_p99_ms=round(float(np.percentile(sl, 99)), 3),
                         p50_vs_offline=round(float(np.percentile(lat, 50)) / OFF["p50"], 1),
                         server_cpu_pct=round(s_cpu), client_cpu_pct=round(c_cpu)))
        print(rows[-1], flush=True)
        time.sleep(3)
finally:
    server.terminate()
    server.wait(timeout=10)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "loadtest.csv"), index=False)
md = ["| Users | Requests | Failures | Req/s | p50 (ms) | p95 (ms) | p99 (ms) | Server p50 | Server p99 | p50 / offline p50 | Server CPU % | Client CPU % |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
md += [f"| {r.users} | {r.requests:,} | {r.failures} | {r.rps} | {r.p50_ms} | {r.p95_ms} | {r.p99_ms} | "
       f"{r.server_p50_ms} | {r.server_p99_ms} | {r.p50_vs_offline}x | {r.server_cpu_pct} | {r.client_cpu_pct} |"
       for r in df.itertuples()]
md += [f"| Lab 9 offline (batch 1, model only) | | | | {OFF['p50']} | {OFF['p95']} | {OFF['p99']} | | | 1.0x | | |"]
open(os.path.join(RES, "loadtest.md"), "w").write("\n".join(md) + "\n")
print("\n" + "\n".join(md))
print("(CPU % = share of ONE logical core; 100% = one core fully busy)")

import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(6, 4))
for c, lab in (("p50_ms", "p50"), ("p95_ms", "p95"), ("p99_ms", "p99")):
    ax.plot(df.users, df[c], marker="o", label=f"online {lab}")
ax.axhline(OFF["p50"], ls="--", c="gray", label="Lab 9 offline p50 (model only)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(LEVELS); ax.set_xticklabels(LEVELS)
ax.set_xlabel("concurrent users"); ax.set_ylabel("latency (ms)")
ax.set_title("Online latency vs concurrency (1 uvicorn worker)")
ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(RES, "loadtest.png"), dpi=120)
print("saved lab10/results/loadtest.csv, loadtest.md, loadtest.png")
