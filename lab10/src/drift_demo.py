"""python lab10\\src\\drift_demo.py
Starts a fresh lab10/logs/requests.jsonl (old one renamed .bak). Alerts: lab10/logs/monitor.log."""
import json
import os

import numpy as np
from fastapi.testclient import TestClient

from monitor import check_drift, current_features, get_logger, load_reference, read_log, report, retrain_decision
from settings import CFG, p

LOG = p(CFG["log_path"])
if os.path.exists(LOG):
    os.replace(LOG, LOG + ".bak")
os.environ["LAB10_LOG"] = LOG
from app import app   # noqa: E402  (import after LAB10_LOG is set)

DAYS = [(1, "normal", lambda x: x),
        (2, "normal", lambda x: x),
        (3, "lighting change +0.3", lambda x: np.clip(x + 0.3, 0, 1)),
        (4, "normal", lambda x: x),
        (5, "dimmer camera x0.8", lambda x: x * 0.8),
        (6, "dimmer camera x0.8", lambda x: x * 0.8),
        (7, "dimmer camera x0.8", lambda x: x * 0.8)]
N = CFG["drift"]["window"]

d = np.load(p(CFG["test_set"]))
X, Y = d["x"].astype(np.float32) / 255, d["y"]
ref = load_reference()
log = get_logger()
history, rows = [], []
with TestClient(app) as client:
    for day, name, shift in DAYS:
        idx = np.random.default_rng(day).choice(len(X), N, replace=False)
        correct = 0
        for i in idx:
            img = shift(X[i]).round(4).tolist()
            r = client.post("/predict", json={"image": img})
            correct += int(r.json()["prediction"] == Y[i])
        acc = correct / N
        alert, det = check_drift(ref, current_features(read_log(LOG, N)))
        report(alert, det, N, label=f"[day {day}: {name}]")
        history.append(dict(day=day, drift_alert=alert, accuracy=acc))
        retrain, why = retrain_decision(history)
        (log.warning if retrain else log.info)(f"[day {day}] accuracy={acc:.4f} -> "
                                                f"{'RETRAIN TRIGGERED: ' if retrain else ''}{why}")
        rows.append(dict(day=day, traffic=name, accuracy=acc, drift_alert=alert,
                         ks_p_mean=det["mean"]["ks_p"], psi_mean=det["mean"]["psi"],
                         ks_p_std=det["std"]["ks_p"], psi_std=det["std"]["psi"],
                         retrain=retrain, reason=why))

os.makedirs(p("lab10", "results"), exist_ok=True)
with open(p("lab10", "results", "drift_demo.json"), "w") as f:
    json.dump(rows, f, indent=2)
print("\n| Day | Traffic | Acc | KS p (mean) | PSI (mean) | KS p (std) | PSI (std) | Drift alert | Retrain |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['day']} | {r['traffic']} | {r['accuracy']:.3f} | {r['ks_p_mean']:.3g} | {r['psi_mean']:.3f} | "
          f"{r['ks_p_std']:.3g} | {r['psi_std']:.3f} | {'YES' if r['drift_alert'] else 'no'} | "
          f"{'YES' if r['retrain'] else 'no'} |")