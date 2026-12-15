"""Locust user (started by loadtest.py). Users post real test images back-to-back (no wait)."""
import json
import os
import random
import time

import numpy as np
from locust import HttpUser, constant, events, task

FIX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "test_1000.npz")
_d = np.load(FIX)
PAYLOADS = [json.dumps({"image": (_d["x"][i] / 255.0).round(4).tolist()}) for i in range(100)]
WARMUP_S = float(os.environ.get("LOCUST_WARMUP_S", "3"))
RAW, _T = [], {}


@events.test_start.add_listener
def _start(environment, **kw):
    _T["start"] = time.time()


@events.request.add_listener
def _on_request(response_time=None, exception=None, start_time=None, **kw):
    if exception is None and start_time and "start" in _T and start_time - _T["start"] >= WARMUP_S:
        RAW.append(response_time)


@events.quitting.add_listener
def _quit(environment, **kw):
    out = os.environ.get("LOCUST_RAW")
    if out:
        with open(out, "w") as f:
            json.dump(RAW, f)


class ApiUser(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        self.client.post("/predict", data=random.choice(PAYLOADS),
                         headers={"Content-Type": "application/json"})