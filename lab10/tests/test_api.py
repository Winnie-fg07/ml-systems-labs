import json

import numpy as np

import model_def
from app import app


def img(fixed_set, i=0):
    return fixed_set[0][i].round(4).tolist()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True and body["params"] == 997434


def test_predict_valid(client, fixed_set):
    r = client.post("/predict", json={"image": img(fixed_set)})
    assert r.status_code == 200
    b = r.json()
    assert len(b["probabilities"]) == 10
    assert abs(sum(b["probabilities"]) - 1) < 1e-4
    assert 0 <= b["prediction"] <= 9 and b["prediction"] == int(np.argmax(b["probabilities"]))
    assert b["label"] == model_def.CLASSES[b["prediction"]]
    assert abs(b["confidence"] - max(b["probabilities"])) < 1e-6


def test_same_input_same_output(client, fixed_set):
    a = client.post("/predict", json={"image": img(fixed_set, 5)}).json()
    b = client.post("/predict", json={"image": img(fixed_set, 5)}).json()
    assert a["probabilities"] == b["probabilities"]


def test_wrong_shape_400(client, fixed_set):
    r = client.post("/predict", json={"image": img(fixed_set)[:20]})
    assert r.status_code == 400
    assert "28" in r.json()["detail"]


def test_out_of_range_400(client):
    r = client.post("/predict", json={"image": [[255.0] * 28] * 28})
    assert r.status_code == 400
    assert "[0, 1]" in r.json()["detail"]


def test_missing_field_400(client, fixed_set):
    r = client.post("/predict", json={"pixels": img(fixed_set)})
    assert r.status_code == 400 and r.json()["error"] == "invalid request body"


def test_not_numbers_400(client):
    r = client.post("/predict", json={"image": [["a"] * 28] * 28})
    assert r.status_code == 400


def test_not_json_400(client):
    r = client.post("/predict", content=b"hello", headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_model_loaded_once(client, fixed_set):
    """Requests reuse the model loaded at startup: no new load, same object."""
    before, model = model_def.LOAD_COUNT, app.state.model
    for i in range(5):
        client.post("/predict", json={"image": img(fixed_set, i)})
    assert model_def.LOAD_COUNT == before and app.state.model is model


def test_every_request_logged(client, fixed_set):
    client.post("/predict", json={"image": img(fixed_set, 7)})
    with open(app.state.log_path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    last = recs[-1]
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms", "input_mean", "input_std"):
        assert key in last
    assert any(r["status"] == 400 for r in recs)    # rejected requests are logged too