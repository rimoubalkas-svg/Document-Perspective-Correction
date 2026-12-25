import cv2
import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from src import quality_model
from src.features import LIMIT

client = TestClient(app)
photo = (quality_model.ROOT / "data/raw/document.jpg").read_bytes()


def post(data, route="/scan", mime="image/png"):
    return client.post(route, content=data, headers={"content-type": mime})


def test_routes(tmp_path, monkeypatch):
    monkeypatch.setattr(quality_model, "MODEL", tmp_path / "missing")
    assert client.get("/health").is_success
    assert client.get("/openapi.json").is_success
    assert not client.get("/model-info").json()["trained"]
    result = post(photo, "/predict-quality").json()
    assert result["prediction"] is None and result["status"] == "Modèle non entraîné"
    response = post(photo)
    assert response.headers["content-type"] == "image/png"
    assert cv2.imdecode(np.frombuffer(response.content, np.uint8), -1).shape == (1754, 1240)


def test_invalid():
    assert post(b"").status_code == post(b"invalid").status_code == 422
    assert post(photo, mime="image/jpeg").status_code == 415
    assert post(photo, mime="text/plain").status_code == 415
    assert post(bytes(LIMIT + 1)).status_code == 413
    assert post(cv2.imencode(".jpg", np.zeros((300, 300, 3), np.uint8))[1].tobytes(), mime="image/jpeg").status_code == 422
