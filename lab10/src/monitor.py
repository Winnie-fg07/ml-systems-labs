"""Drift detection and retraining policy.
    python lab10\\src\\monitor.py        (checks the last 300 requests in lab10/logs/requests.jsonl)
Features: per-image mean and std of the pixels. Alert if KS p < 0.01 or PSI > 0.2 for any feature."""
import argparse
import json
import logging
import os

import numpy as np
from scipy.stats import ks_2samp

from settings import CFG, p

FEATURES = ("mean", "std")
D = CFG["drift"]
R = CFG["retrain"]


def get_logger():
    log = logging.getLogger("lab10.monitor")
    if not log.handlers:
        os.makedirs(os.path.dirname(p(CFG["monitor_log"])), exist_ok=True)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for h in (logging.FileHandler(p(CFG["monitor_log"]), encoding="utf-8"), logging.StreamHandler()):
            h.setFormatter(fmt)
            log.addHandler(h)
        log.setLevel(logging.INFO)
    return log


def load_reference():
    r = np.load(p(CFG["reference"]))
    return {f: r[f] for f in FEATURES}


def read_log(path, last=None):
    """Successful requests (status 200) from a JSONL request log, the last `last` of them."""
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    recs = [r for r in recs if r.get("status") == 200]
    return recs[-last:] if last else recs


def current_features(records):
    return {f: np.array([r["input_" + f] for r in records], dtype=float) for f in FEATURES}


def psi(ref, cur, bins=D["psi_bins"], eps=1e-4):
    """Population Stability Index, bins at the reference deciles."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.clip(np.histogram(ref, edges)[0] / len(ref), eps, None)
    a = np.clip(np.histogram(cur, edges)[0] / len(cur), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def check_drift(ref, cur, ks_p=D["ks_p"], psi_max=D["psi_max"]):
    """Returns (alert, details per feature: ks_stat, ks_p, psi, alert)."""
    details, alert = {}, False
    for f in FEATURES:
        ks = ks_2samp(ref[f], cur[f])
        s = psi(ref[f], cur[f])
        a = bool(ks.pvalue < ks_p or s > psi_max)
        details[f] = dict(ks_stat=round(float(ks.statistic), 4), ks_p=float(f"{ks.pvalue:.3g}"),
                          psi=round(s, 4), alert=a, cur_mean=round(float(cur[f].mean()), 4),
                          ref_mean=round(float(ref[f].mean()), 4))
        alert = alert or a
    return alert, details


def retrain_decision(history, ref_accuracy=CFG["lab8_accuracy"],
                     days=R["consecutive_drift_days"], max_drop=R["max_accuracy_drop"]):
    """Retrain if the drift alert fired on 3 consecutive days (ending today), or if today's labelled
    accuracy is more than 0.05 (5 points, absolute) below the reference accuracy.
    history: list of dicts in day order with 'drift_alert' (bool) and 'accuracy' (float or None)."""
    streak = 0
    for h in reversed(history):
        if not h["drift_alert"]:
            break
        streak += 1
    acc = history[-1].get("accuracy") if history else None
    if acc is not None and ref_accuracy - acc > max_drop:
        return True, f"accuracy {acc:.4f} is {ref_accuracy - acc:.4f} below reference {ref_accuracy:.4f} (> {max_drop})"
    if streak >= days:
        return True, f"drift alert on {streak} consecutive days (>= {days})"
    return False, f"no trigger (drift streak {streak}/{days}" + (f", accuracy {acc:.4f})" if acc is not None else ")")


def report(alert, details, n, label=""):
    log = get_logger()
    txt = "; ".join(f"{f}: KS={d['ks_stat']} p={d['ks_p']} PSI={d['psi']}" for f, d in details.items())
    if alert:
        log.warning(f"DRIFT ALERT {label} window={n} {txt}")
    else:
        log.info(f"no drift {label} window={n} {txt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=p(CFG["log_path"]))
    ap.add_argument("--window", type=int, default=D["window"])
    a = ap.parse_args()
    recs = read_log(a.log, a.window)
    if len(recs) < 30:
        raise SystemExit(f"only {len(recs)} successful requests in {a.log}: need at least 30")
    alert, det = check_drift(load_reference(), current_features(recs))
    report(alert, det, len(recs), label=f"[{os.path.basename(a.log)}]")
    print(json.dumps(det, indent=2))