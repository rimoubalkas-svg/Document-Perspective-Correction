import hashlib
import json
import random

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app
from scripts.evaluate_cv import iou
from scripts.smartdoc import DATASET, FRAMES, MANIFEST, OUT, degrade, selection
from src.features import decode, measure
from src.quality_model import LABELS, MODEL, NAMES, REPORT, ROOT, evaluate, load


def test_geometry_and_augmentation():
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert iou(square, square[::-1]) == 1
    assert iou(square, np.array(square) + 100) == 0
    img = decode((ROOT / "data/raw/document.jpg").read_bytes())
    for kind, feature in [("light", "brightness"), ("blur", "sharpness")]:
        low, high = [degrade(img, kind, level, random.Random(42))[0] for level in (0, 1)]
        assert measure(high)[feature] < measure(low)[feature]


@pytest.mark.skipif(not MANIFEST.exists() or not FRAMES.exists(), reason="SmartDoc local requis")
def test_real_partition():
    records = json.loads(MANIFEST.read_text())["records"]
    assert [r["path"] for r in records] == [pool[0]["image_path"] for _, pool in selection()]
    assert len({r["source"] for r in records}) == 300
    assert all(r["label"] is None for r in records)
    for key in ("group", "sequence"):
        splits = {}
        for r in records:
            assert splits.setdefault(r[key], r["split"]) == r["split"]
    assert len(splits) == 150


@pytest.mark.skipif(not MODEL.exists() or not DATASET.exists(), reason="Expérience locale requise")
def test_artifacts_and_inference():
    bundle = load()
    report = json.loads(REPORT.read_text(encoding="utf8"))
    assert bundle["run"] == report["run"]
    assert bundle["metadata"]["manifest_sha256"] == hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    rows = [r for r in json.loads(DATASET.read_text()) if r["split"] == "test"]
    pred = bundle["model"].predict([[r["features"][key] for key in NAMES] for r in rows])
    assert np.mean(pred == [r["label"] for r in rows]) == report["scores"]["Forêt aléatoire"]["metrics"]["accuracy"]
    assert json.loads((OUT / "vision.json").read_text())["n"] == 60
    client = TestClient(app)
    assert client.get("/model-info").json()["positive"] == LABELS[1]
    photo = (FRAMES / json.loads(MANIFEST.read_text())["records"][0]["path"]).read_bytes()
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    ui.radio[0].set_value("Analyse de qualité").run()
    for kind in (None, "blur", "light"):
        data = photo
        if kind:
            frame = degrade(decode(photo), kind, 1, random.Random(42))[0]
            data = cv2.imencode(".jpg", frame)[1].tobytes()
        result = client.post("/predict-quality", content=data, headers={"content-type": "image/jpeg"}).json()
        assert result["prediction"] == evaluate(decode(data))["prediction"]
        ui.get("file_uploader")[0].upload("scan.jpg", data, "image/jpeg").run()
        assert not ui.exception
        assert bool(ui.success) == (result["prediction"] == LABELS[0])
        assert ui.metric[0].value == f"{result['features']['sharpness']:.1f}"
