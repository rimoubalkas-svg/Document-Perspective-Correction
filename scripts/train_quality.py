import json
import argparse
import hashlib
import sklearn
from collections import Counter
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from scripts.prepare_dataset import DATA, SEED
from src.quality_model import LABELS, MODEL, NAMES, REPORT


def score(model, held, truth):
    times, pred = [], []
    for row in held:
        start = perf_counter()
        prediction = model.predict(row[None])[0]
        times.append(1000 * (perf_counter() - start))
        pred.append(str(prediction))
    return dict(latency_ms=float(np.mean(times)), median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)) if len(times) >= 20 else None,
                matrix=confusion_matrix(truth, pred, labels=LABELS).tolist(),
                metrics=classification_report(truth, pred, labels=LABELS, output_dict=True, zero_division=0))


def train(data, model_path, report_path, manifest=None):
    rows = json.loads(data.read_text(encoding="utf8"))
    partitions = ["train", "test"] + (["validation"] if manifest else [])
    if set(r["split"] for r in rows) != set(partitions):
        raise ValueError("Partitions inattendues.")
    parts = {key: [r for r in rows if r["split"] == key] for key in partitions}
    for field in ("group", "source", "sequence") if manifest else ("group", "source"):
        seen = set()
        for part in parts.values():
            ids = {r[field] for r in part}
            if ids & seen:
                raise ValueError("Séparation des documents invalide.")
            seen.update(ids)
    x = {k: np.array([[r["features"][key] for key in NAMES] for r in part]) for k, part in parts.items()}
    y = {k: [r["label"] for r in part] for k, part in parts.items()}
    if any(set(labels) != set(LABELS) for labels in y.values()):
        raise ValueError("Deux classes requises dans chaque partition.")
    metadata = dict(seed=SEED, positive=LABELS[1], sklearn=sklearn.__version__,
                    preprocessing="RGB to BGR, OpenCV grayscale, Laplacian CV_64F, dark<20, bright>245",
                    data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                    groups={key: sorted({r["group"] for r in part}) for key, part in parts.items()})
    if manifest:
        doc = json.loads(manifest.read_text())
        if Counter((r["source"], r["group"], r["split"]) for r in rows) != Counter(
                (r["source"], r["group"], r["split"]) for r in doc["records"] for _ in range(2)):
            raise ValueError("Manifeste incompatible.")
        metadata.update(dataset=doc["dataset"], manifest=str(manifest),
                        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                        task="synthetic mild vs severe")
    report = dict(run=uuid4().hex, metadata=metadata, seed=SEED, scores={}, validation_scores={},
                  **{key: Counter(values) for key, values in y.items()})
    forest = RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight="balanced")
    for name, model in [("Classe majoritaire", DummyClassifier(strategy="most_frequent")),
                        ("Forêt aléatoire", forest)]:
        model.fit(x["train"], y["train"])
        if manifest:
            report["validation_scores"][name] = score(model, x["validation"], y["validation"])
        report["scores"][name] = score(model, x["test"], y["test"])
    for path in (model_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(metadata=metadata, model=forest, features=NAMES, labels=LABELS, run=report["run"]), model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    from scripts.smartdoc import DATASET, MANIFEST
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true", help="Utiliser les photos locales validées")
    raw = parser.parse_args().raw
    if not raw:
        if not DATASET.exists():
            raise SystemExit("Exécutez python -m scripts.smartdoc.")
        print(json.dumps(train(DATASET, MODEL, REPORT, MANIFEST), indent=2))
    elif not DATA.exists():
        raise SystemExit("Exécutez d’abord python -m scripts.prepare_dataset.")
    else:
        print(json.dumps(train(DATA, MODEL, REPORT), indent=2))
