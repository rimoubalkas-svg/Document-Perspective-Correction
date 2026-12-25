"""Local single-reviewer worksheet. Serialize Streamlit sessions and replace atomically."""
import csv
import io
import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path
from threading import Lock

from src.quality_model import LABELS

LOCK = Lock()


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(temp.name, path)


def read_sheet(folder):
    records = json.loads((folder / "manifest.json").read_text(encoding="utf8"))["records"]
    expected = {r["path"]: r for r in records if r["split"] == "test"}
    data = (folder / "review.csv").read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    rows = list(reader)
    if (not rows or reader.fieldnames != ["path", "label"] or len(rows) != len(expected)
            or {r["path"] for r in rows} != set(expected)
            or any(None in r or r["label"] not in ["", *LABELS] for r in rows)):
        raise ValueError("Feuille de validation incompatible avec le manifeste.")
    return rows, expected, data


def photo_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Chemin de photo incorrect.")
    return path


def move(folder, snapshot, index, action, label=None):
    with LOCK:
        rows, _, data = read_sheet(folder)
        if snapshot != data:
            raise ValueError("La feuille a changé. Actualisez la page.")
        if action == "save":
            if label not in LABELS:
                raise ValueError("Sélectionnez votre décision.")
            rows[index]["label"] = label
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=["path", "label"])
            writer.writeheader()
            writer.writerows(rows)
            data = stream.getvalue().encode("utf-8-sig")
            atomic(folder / "review.csv", data)
        target = max(0, index - 1) if action == "back" else (index + 1) % len(rows)
        if action == "save":
            target = next((j for j in [*range(index+1, len(rows)), *range(index)]
                           if not rows[j]["label"]), index)
        atomic(folder / "cursor.json", json.dumps(dict(path=rows[target]["path"],
               revision=sha256(data).hexdigest())).encode())
        return target


def resume(folder, rows, data):
    try:
        cursor = json.loads((folder / "cursor.json").read_text())
        if cursor["revision"] == sha256(data).hexdigest():
            return [r["path"] for r in rows].index(cursor["path"])
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return next((i for i, r in enumerate(rows) if not r["label"]), 0)
