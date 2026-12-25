from pathlib import Path
from time import perf_counter

import joblib

from src.features import NAMES, measure
from src.recommendations import advice

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/quality.joblib"
REPORT = ROOT / "artifacts/evaluation/report.json"
LABELS = ["Acceptable", "Retake Recommended"]


def load():
    if MODEL.is_file():
        bundle = joblib.load(MODEL)
        if bundle["features"] == NAMES and bundle["labels"] == LABELS:
            return bundle
    return None


def evaluate(image, uncertain=False):
    start = perf_counter()
    values = measure(image)
    bundle = load()
    prediction = None
    if bundle:
        prediction = str(bundle["model"].predict([list(values.values())])[0])
    return dict(features=values, prediction=prediction,
                status="Modèle disponible" if bundle else "Modèle non entraîné",
                recommendations=advice(values, uncertain),
                latency_ms=round((perf_counter() - start) * 1000, 3))
