import csv
import json
import shutil
from hashlib import sha256

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app
from scripts import review
from scripts.smartdoc import FRAMES, MANIFEST, OUT
from src import review_ui
from src.features import decode
from src.quality_model import LABELS, MODEL, ROOT
from src.review_store import move, photo_path, read_sheet, resume
from src.services import scan


@pytest.fixture
def sheet(tmp_path):
    if not MANIFEST.exists():
        pytest.skip("Manifeste local requis")
    shutil.copy(MANIFEST, tmp_path / "manifest.json")
    review.review(tmp_path)
    return tmp_path


def test_persistence(sheet):
    rows, _, data = read_sheet(sheet)
    assert resume(sheet, rows, data) == 0
    move(sheet, data, 0, "skip")
    assert resume(sheet, rows, data) == 1
    move(sheet, data, 1, "back")
    move(sheet, data, 0, "save", LABELS[1])
    with pytest.raises(ValueError):
        move(sheet, data, 0, "save", LABELS[0])
    rows, _, data = read_sheet(sheet)
    assert rows[0]["label"] == LABELS[1] and resume(sheet, rows, data) == 1
    with pytest.raises(ValueError):
        review.review(sheet)
    with pytest.raises(ValueError):
        photo_path(sheet, "../outside.jpg")


@pytest.mark.skipif(not FRAMES.exists(), reason="Photos locales requises")
def test_review_page(sheet, monkeypatch):
    monkeypatch.setattr(review_ui, "OUT", sheet)
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    ui.sidebar.radio[0].set_value("Validation humaine").run()
    assert not ui.exception and ui.main.radio[0].value is None
    ui.main.radio[0].set_value("Photo à reprendre (1)").run()
    next(b for b in ui.button if b.label == "Valider et suivant").click().run()
    assert not ui.exception and read_sheet(sheet)[0][0]["label"] == LABELS[1]
    assert ui.main.radio[0].value is None
    next(b for b in ui.button if b.label == "Précédent").click().run()
    assert ui.main.radio[0].value == "Photo à reprendre (1)"
    next(b for b in ui.button if b.label == "Passer").click().run()
    assert ui.session_state.review_index == 1
    ui.sidebar.radio[0].set_value("Tableau de bord").run()
    assert not ui.exception


@pytest.mark.skipif(not MODEL.exists(), reason="Modèle local requis")
def test_completed_fixture_only(sheet):
    rows, _, data = read_sheet(sheet)
    for i in range(len(rows)):
        move(sheet, data, i, "save", LABELS[i % 2])
        data = (sheet / "review.csv").read_bytes()
    result = review.review(sheet)
    assert result["revision"] == sha256(data).hexdigest()
    assert np.sum(result["matrix"]) == len(rows)


@pytest.mark.skipif(not FRAMES.exists() or not MANIFEST.exists(), reason="Photos locales requises")
def test_real_png_modes():
    client = TestClient(app)
    rows = json.loads(MANIFEST.read_text())["records"]
    for bg, mode, label in [(1, "gray", "Niveaux de gris"), (4, "color", "Couleurs d’origine"),
                            (5, "bw", "Noir et blanc")]:
        row = next(r for r in rows if r["split"] == "validation" and r["background"] == f"background0{bg}")
        data = (FRAMES / row["path"]).read_bytes()
        image = decode(data)
        result = scan(image, "a4_portrait", label, 50, 150)
        assert not np.array_equal(result["detected"], image)
        assert result["count"] > 0 and result["steps"]["Contours de Canny"].any()
        response = client.post("/scan?mode=" + mode, content=data, headers={"content-type": "image/jpeg"})
        png = cv2.imdecode(np.frombuffer(response.content, np.uint8), -1)
        assert png.shape[:2] == (1754, 1240)
        np.testing.assert_array_equal(png, result["final"])
        assert response.headers["x-corners-uncertain"] == str(result["uncertain"]).lower()
