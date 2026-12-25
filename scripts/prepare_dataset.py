import hashlib
import json
import random

import cv2
import numpy as np

from src.features import decode, measure
from src.quality_model import LABELS, ROOT

DATA = ROOT / "data/quality.json"
SEED = 42


def variants(image):
    yield "original", image
    yield "blur", cv2.GaussianBlur(image, (21, 21), 6)
    yield "dark", np.uint8(image * .25)
    yield "bright", cv2.add(image, (115, 115, 115, 0))
    yield "flat", np.uint8(image * .2 + 100)


def prepare(folder, output):
    sources = {}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            group = path.stem if path.parent == folder else path.relative_to(folder).parts[0]
            sources.setdefault(group.casefold(), []).append(path)
    groups = sorted(sources)
    if len(groups) < 5:
        raise ValueError(f"{len(groups)} document(s) détecté(s). Minimum requis : 5 documents distincts.")
    random.Random(SEED).shuffle(groups)
    test = set(groups[:max(1, round(len(groups) * .2))])
    seen = set()
    rows = []
    for group in groups:
        split = "test" if group in test else "train"
        for path in sources[group]:
            image = decode(path.read_bytes())
            digest = hashlib.sha256(image).hexdigest()
            if digest in seen:
                raise ValueError(f"Doublon : {path}")
            seen.add(digest)
            for kind, frame in variants(image):
                rows.append(dict(group=group, source=digest, split=split, variant=kind,
                                 label=LABELS[int(kind != "original")], features=measure(frame)))
    output.write_text(json.dumps(rows, indent=2), encoding="utf8")
    return rows


if __name__ == "__main__":
    try:
        print(len(prepare(ROOT / "data/raw", DATA)), "exemples")
    except ValueError as error:
        raise SystemExit(str(error))
