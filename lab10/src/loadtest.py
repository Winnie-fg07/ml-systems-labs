"""python lab10\\src\\loadtest.py   (about 2.5 min; close other programs, laptop plugged in)"""
import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

from settings import CFG, p

LEVELS = [1, 10, 50, 100]
DURATION = os.environ.get("LOAD_DURATION", "30s")
PORT = 8000
HOST = f"http://127.0.0.1:{PORT}"
RES = p("lab10", "results")
LOAD_LOG = p("lab10", "logs", "requests_load.jsonl")
OFF = CFG["lab9_offline_ms"]
os.makedirs(RES, exist_ok=True)
os.makedirs(os.path.dirname(LOAD_LOG), exist_ok=True)
if os.path.exists(LOAD_LOG):
    os.remove(LOAD_LOG)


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

    for u in LEVELS:
        print(f"\n=== {u} users, {DURATION} ===", flush=True)
        start = n_lines(LOAD_LOG)
        raw_path = os.path.join(RES, f"raw_u{u}.json")
        subprocess.run([sys.executable, "-m", "locust", "-f", p("lab10", "src", "locustfile.py"), "--headless",
                        "-u", str(u), "-r", str(u), "-t", DURATION, "--host", HOST,
                        "--csv", os.path.join(RES, f"locust_u{u}"), "--only-summary", "--loglevel", "WARNING"],
                       env=dict(os.environ, LOCUST_RAW=raw_path))
        rt = np.array(json.load(open(raw_path)))
        st = pd.read_csv(os.path.join(RES, f"locust_u{u}_stats.csv"))
        agg = st[st["Name"] == "Aggregated"].iloc[0]
        sl = server_latencies(LOAD_LOG, start)
        rows.append(dict(users=u, requests=int(agg["Request Count"]), failures=int(agg["Failure Count"]),
                         rps=round(float(agg["Requests/s"]), 1),
                         p50_ms=round(float(np.percentile(rt, 50)), 2), p95_ms=round(float(np.percentile(rt, 95)), 2),
                         p99_ms=round(float(np.percentile(rt, 99)), 2),
                         server_p50_ms=round(float(np.percentile(sl, 50)), 3),
                         server_p99_ms=round(float(np.percentile(sl, 99)), 3),
                         p50_vs_offline=round(float(np.percentile(rt, 50)) / OFF["p50"], 1)))
        print(rows[-1], flush=True)
        time.sleep(3)
finally:
    server.terminate()
    server.wait(timeout=10)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "loadtest.csv"), index=False)
md = ["| Users | Requests | Failures | Req/s | p50 (ms) | p95 (ms) | p99 (ms) | Server p50 | Server p99 | p50 / offline p50 |",
      "|---|---|---|---|---|---|---|---|---|---|"]
md += [f"| {r.users} | {r.requests:,} | {r.failures} | {r.rps} | {r.p50_ms} | {r.p95_ms} | {r.p99_ms} | "
       f"{r.server_p50_ms} | {r.server_p99_ms} | {r.p50_vs_offline}x |" for r in df.itertuples()]
md += [f"| Lab 9 offline (batch 1, model only) | | | | {OFF['p50']} | {OFF['p95']} | {OFF['p99']} | | | 1.0x |"]
open(os.path.join(RES, "loadtest.md"), "w").write("\n".join(md) + "\n")
print("\n" + "\n".join(md))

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