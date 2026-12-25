"""Create a blind test worksheet once, then evaluate manually reviewed rows."""
import csv
import json

from sklearn.metrics import classification_report, confusion_matrix

from hashlib import sha256
from scripts.smartdoc import OUT
from src.review_store import read_sheet, atomic
from src.quality_model import LABELS, NAMES, load


def review(folder=OUT):
    records = {r["path"]: r for r in json.loads((folder / "manifest.json").read_text())["records"] if r["split"] == "test"}
    sheet = folder / "review.csv"
    if not sheet.exists():
        with sheet.open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "label"])
            writer.writerows((path, "") for path in records)
        print(sheet)
        return
    rows, records, data = read_sheet(folder)
    if any(not r["label"] for r in rows):
        raise ValueError("Terminez la validation avant le calcul.")
    reviewed = [r for r in rows if r["label"]]
    truth = [r["label"] for r in reviewed]
    if set(truth) != set(LABELS):
        raise ValueError("Deux classes annotées sont nécessaires.")
    bundle = load()
    if not bundle:
        raise ValueError("Modèle non entraîné.")
    manifest = (folder / "manifest.json").read_bytes()
    if bundle.get("metadata", {}).get("manifest_sha256") != sha256(manifest).hexdigest():
        raise ValueError("Le modèle ne correspond pas au manifeste.")
    x = [[records[r["path"]]["features"][key] for key in NAMES] for r in reviewed]
    pred = bundle["model"].predict(x)
    result = dict(revision=sha256(data).hexdigest(), run=bundle["run"], n=len(x), matrix=confusion_matrix(truth, pred, labels=LABELS).tolist(),
                  metrics=classification_report(truth, pred, labels=LABELS, output_dict=True, zero_division=0))
    atomic(folder / "manual.json", json.dumps(result, indent=2).encode())
    return result


if __name__ == "__main__":
    try:
        review()
    except ValueError as error:
        raise SystemExit(str(error))
