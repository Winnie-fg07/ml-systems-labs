"""python lab10\\src\\smoke.py   (server must be running in another terminal)"""
import json
import urllib.error
import urllib.request

import numpy as np

from model_def import CLASSES
from settings import CFG, p

URL = "http://127.0.0.1:8000"


def call(path, body=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


d = np.load(p(CFG["test_set"]))
img = (d["x"][0] / 255).round(4).tolist()
print("GET /health ->", *call("/health"))
s, r = call("/predict", {"image": img})
print(f"\nPOST /predict (true label {CLASSES[d['y'][0]]}) -> {s}",
      {k: r[k] for k in ("prediction", "label", "confidence", "latency_ms")})
print("\nwrong shape     ->", *call("/predict", {"image": img[:27]}))
print("out of range    ->", *call("/predict", {"image": [[2.0] * 28] * 28}))
print("missing 'image' ->", *call("/predict", {"pixels": img}))
print("not JSON        ->", *call("/predict", b"hello"))