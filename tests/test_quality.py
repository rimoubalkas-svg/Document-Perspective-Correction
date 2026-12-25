import json

import cv2
import numpy as np
import pytest
from sklearn.metrics import confusion_matrix

from scripts.prepare_dataset import prepare
from scripts.train_quality import train
from src import quality_model as quality
from src.features import measure


def test_split_training(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    data, model, report = [tmp_path / name for name in ("data.json", "forest", "report.json")]
    with pytest.raises(ValueError):
        prepare(tmp_path, data)
    for i in range(5):
        frame = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / f"{i}.png"), frame)
    rows = prepare(tmp_path, data)
    assert rows == prepare(tmp_path, data)
    assert len(rows) == 25
    for group in range(5):
        assert len({r["split"] for r in rows if r["group"] == str(group)}) == 1
    train(data, model, report)
    monkeypatch.setattr(quality, "MODEL", model)
    assert quality.evaluate(frame)["prediction"] in quality.LABELS
    test = [r for r in rows if r["split"] == "test"]
    pred = quality.load()["model"].predict([list(r["features"].values()) for r in test])
    matrix = confusion_matrix([r["label"] for r in test], pred, labels=quality.LABELS)
    assert json.loads(report.read_text())["scores"]["Forêt aléatoire"]["matrix"] == matrix.tolist()
    rows[0]["split"] = "train"
    data.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        train(data, model, report)


def test_dark():
    image = np.zeros((80, 80, 3), np.uint8)
    assert measure(image)["dark"] == 1
    assert any("sombre" in msg for msg in quality.advice(measure(image)))
