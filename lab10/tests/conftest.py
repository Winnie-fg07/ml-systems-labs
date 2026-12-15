import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    """One TestClient for all API tests. The request log goes to a temp file, not lab10/logs."""
    os.environ["LAB10_LOG"] = str(tmp_path_factory.mktemp("logs") / "requests.jsonl")
    from fastapi.testclient import TestClient
    from app import app
    with TestClient(app) as c:      # 'with' runs the startup (model load) once
        yield c


@pytest.fixture(scope="session")
def fixed_set():
    import numpy as np
    from settings import CFG, p
    d = np.load(p(CFG["test_set"]))
    return d["x"].astype(np.float32) / 255, d["y"]