import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from src.quality_model import ROOT


def test_workspace():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.get("file_uploader")[0].upload("photo.png", (ROOT / "data/raw/document.jpg").read_bytes(), "image/png").run()
    app.button[0].click().run()
    assert not app.exception
    scans = app.session_state["scan"]
    for key, data in zip(("corrected", "final"), scans["downloads"]):
        assert np.array_equal(cv2.imdecode(np.frombuffer(data, np.uint8), -1), scans[key])
    for index in (1, 2, 3, 4, 0):
        app.radio[0].set_value(app.radio[0].options[index]).run()
        assert not app.exception
    assert len(app.get("download_button")) == 2
    assert app.session_state["scan"]["downloads"] == scans["downloads"]
