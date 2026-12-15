"""Lab 10 inference service. Start from the repo root:
    python -m uvicorn app:app --app-dir lab10/src --port 8000"""
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List

import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import model_def
from preprocess import InputError, features, input_hash, to_tensor, validate_image
from settings import CFG, p


class PredictRequest(BaseModel):
    image: List[List[float]]          # 28 x 28, values in [0, 1]


class PredictResponse(BaseModel):
    prediction: int
    label: str
    confidence: float
    probabilities: List[float]        # 10 values, sum to 1
    latency_ms: float                 # inside the server: validation + preprocessing + model


_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # runs ONCE at startup: threads, model, request log
    torch.set_num_threads(int(os.environ.get("LAB10_THREADS", CFG["torch_threads"])))
    app.state.model, app.state.model_info = model_def.load_model(p(CFG["model_path"]))
    app.state.log_path = os.environ.get("LAB10_LOG", p(CFG["log_path"]))
    os.makedirs(os.path.dirname(app.state.log_path), exist_ok=True)
    app.state.log_file = open(app.state.log_path, "a", encoding="utf-8")
    yield
    app.state.log_file.close()


app = FastAPI(title="Fashion-MNIST classifier (Lab 10)", version="1.0", lifespan=lifespan)


def log_request(status, latency_ms, arr=None, prediction=None, confidence=None, error=None):
    rec = dict(time=datetime.now(timezone.utc).isoformat(timespec="milliseconds"), status=status,
               input_hash=None if arr is None else input_hash(arr),
               prediction=prediction, confidence=confidence, latency_ms=round(latency_ms, 4))
    if arr is not None:
        rec.update(features(arr))
    if error:
        rec["error"] = error[:200]
    line = json.dumps(rec)
    with _lock:
        app.state.log_file.write(line + "\n")
        app.state.log_file.flush()


@app.exception_handler(RequestValidationError)
async def bad_body(request: Request, exc: RequestValidationError):
    """Body is not JSON or not {"image": [[numbers]]}: 400 instead of FastAPI's default 422."""
    detail = [f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:5]]
    log_request(400, 0.0, error="invalid body: " + "; ".join(detail))
    return JSONResponse(status_code=400, content={
        "error": "invalid request body",
        "expected": {"image": "28x28 list of lists of numbers in [0, 1]"},
        "detail": detail})


@app.get("/health")
def health():
    loaded = getattr(app.state, "model", None) is not None
    return {"status": "ok" if loaded else "not ready", "model_loaded": loaded,
            "load_count": model_def.LOAD_COUNT, "torch_threads": torch.get_num_threads(),
            **getattr(app.state, "model_info", {})}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    try:
        arr = validate_image(req.image)
    except InputError as e:
        log_request(400, (time.perf_counter() - t0) * 1000, error=str(e))
        return JSONResponse(status_code=400, content={"error": "invalid image", "detail": str(e)})
    with torch.inference_mode():
        probs = torch.softmax(app.state.model(to_tensor(arr)), dim=1)[0]
    k = int(probs.argmax())
    conf = float(probs[k])
    latency = (time.perf_counter() - t0) * 1000
    log_request(200, latency, arr, k, round(conf, 5))
    return PredictResponse(prediction=k, label=model_def.CLASSES[k], confidence=conf,
                           probabilities=[float(v) for v in probs], latency_ms=latency)