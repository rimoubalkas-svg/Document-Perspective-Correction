import json
from datetime import datetime
import hashlib
from collections import Counter

import cv2
import numpy as np

from scripts.smartdoc import OUT, FRAMES, MANIFEST
from src.services import scan
from src.features import decode


def iou(a, b):
    a, b = [cv2.convexHull(np.float32(q)) for q in (a, b)]
    intersection = cv2.intersectConvexConvex(a, b)[0]
    return intersection / (cv2.contourArea(a) + cv2.contourArea(b) - intersection)


def evaluate():
    destination = OUT / "scans" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    destination.mkdir(parents=True)
    rows = []
    saved = set()
    for r in json.loads(MANIFEST.read_text())["records"]:
        if r["split"] != "test":
            continue
        img = decode((FRAMES / r["path"]).read_bytes())
        gt = np.float32(r["corners"])
        partial = bool((gt < 0).any() or (gt >= img.shape[1::-1]).any())
        row = dict(path=r["path"], background=r["background"], partial=partial, iou=0., success=False)
        rows.append(row)
        try:
            result = scan(img, "a4_portrait", "Niveaux de gris", 50, 150)
        except (ValueError, cv2.error, RuntimeError) as error:
            row["error"] = str(error)
            continue
        score = iou(gt, result["corners"])
        row.update(iou=score, success=score >= .8, method=result["method"],
                   uncertain=result["uncertain"], ms=result["latency_ms"],
                   predicted=np.asarray(result["corners"]).tolist())
        key = r["background"] + ("-ok" if row["success"] else "-failure")
        if key not in saved:
            folder = destination / "examples" / key
            folder.mkdir(parents=True, exist_ok=True)
            row["example"] = key
            saved.add(key)
            for name, frame in zip(("original", "canny", "hough", "corners", "corrected", "gray"),
                                   (img, result["steps"]["Contours de Canny"], result["steps"]["Segments de Hough"],
                                    result["detected"], result["corrected"], result["gray"])):
                if not cv2.imwrite(str(folder / (name + ".png")), frame):
                    raise IOError(name)
    report = dict(manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), n=len(rows), returned=sum("error" not in r for r in rows),
                  successes=sum(r["success"] for r in rows), partial=sum(r["partial"] for r in rows),
                  mean_iou=float(np.mean([r["iou"] for r in rows])),
                  by_background=Counter(r["background"] for r in rows if r["success"]))
    print(report)
    (destination / "vision.json").write_text(json.dumps(dict(**report, rows=rows), indent=2))


if __name__ == "__main__":
    evaluate()
