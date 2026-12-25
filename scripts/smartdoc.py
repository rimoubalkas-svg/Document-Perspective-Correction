"""Read SmartDoc frames in place. Select two distant frames per capture."""
import csv
import gzip
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from scripts.prepare_dataset import SEED
from src.features import decode, measure
from src.quality_model import ROOT, LABELS

FRAMES = Path(r"D:\DSmartDoc-Dataset\frames")
OUT = ROOT / "artifacts/smartdoc"
MANIFEST = OUT / "manifest.json"
DATASET = OUT / "features.json"
VERSION = "SmartDoc 2015 Challenge 1 v2.0.0"


def selection(root=FRAMES):
    rng = random.Random(SEED)
    sequences = defaultdict(list)
    categories = defaultdict(set)
    with gzip.open(root / "metadata.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            categories[row["modeltype_name"]].add(row["model_name"])
            sequences[row["bg_name"], row["model_name"]].append(row)
    if len(sequences) != 150 or "2.0.0" not in (root / "VERSION").read_text():
        raise ValueError("Version ou nombre de séquences inattendu.")
    splits = {}
    for category in sorted(categories):
        docs = sorted(categories[category])
        rng.shuffle(docs)
        splits.update(zip(docs, ["train"] * 3 + ["validation", "test"], strict=True))
    for (bg, doc), frames in sorted(sequences.items()):
        frames.sort(key=lambda r: int(r["frame_index"]))
        n = len(frames) // 3
        for window, pool in enumerate((frames[:n], frames[-n:])):
            rng.shuffle(pool)
            yield split_info(bg, doc, splits[doc], window), pool


def split_info(bg, doc, split, window):
    return dict(group=doc, background=bg, sequence=f"{bg}/{doc}", split=split, window=window)


def degrade(img, kind, severe, rng):
    ranges = {"blur": ((.35, .65), (1.8, 3.5)), "light": ((.88, .98), (.25, .5)),
              "exposure": ((1.02, 1.1), (1.6, 2.3)), "contrast": ((.85, .98), (.2, .45))}
    v = round(rng.uniform(*ranges[kind][severe]), 4)
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), v), v
    offset = 128 * (1 - v) if kind == "contrast" else 0
    return cv2.convertScaleAbs(img, alpha=v, beta=offset), v


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    records, rows, errors = [], [], []
    seen = set()
    rng = random.Random(SEED)
    with (OUT / "errors.log").open("w", encoding="utf8") as log:
        for i, (meta, pool) in enumerate(selection()):
            for r in pool:
                path = r["image_path"]
                try:
                    raw = (FRAMES / path).read_bytes()
                    if not raw.endswith(b"\xff\xd9"):
                        raise ValueError("JPEG incomplet")
                    img = decode(raw, "image/jpeg")
                    digest = hashlib.sha256(img).hexdigest()
                    if digest in seen:
                        raise ValueError("Doublon")
                except (ValueError, OSError) as error:
                    errors.append(path)
                    print(path, error, file=log, flush=True)
                    continue
                seen.add(digest)
                break
            else:
                raise ValueError("Aucune image valide pour " + meta["sequence"])
            corners = [[float(r[c + "_x"]), float(r[c + "_y"])] for c in ("tl", "tr", "br", "bl")]
            rec = dict(**meta, source=digest, path=path, frame=int(r["frame_index"]),
                       model_id=int(r["model_id"]), corners=corners, features=measure(img), label=None)
            records.append(rec)
            kind = rng.choice(["blur", "light", "exposure", "contrast"])
            for severity, label in enumerate(LABELS):
                frame, parameter = degrade(img, kind, severity, rng)
                rows.append(dict(**meta, source=digest, variant=kind, parameter=parameter,
                                 label=label, features=measure(frame)))
            if i % 50 == 0:
                print(i, path, flush=True)
    manifest = dict(dataset=VERSION, root=str(FRAMES), seed=SEED, skipped=errors,
                    selection="one random frame from first and last thirds per sequence",
                    metadata_sha256=hashlib.sha256((FRAMES / "metadata.csv.gz").read_bytes()).hexdigest(),
                    records=records)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    DATASET.write_text(json.dumps(rows, indent=2), encoding="utf8")
    print(len(records), len(rows), len(errors))


if __name__ == "__main__":
    prepare()
