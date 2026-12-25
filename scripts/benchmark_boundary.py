"""Compare detectors on one manifest partition without replacing historical files."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from time import perf_counter

import cv2
import numpy as np

from scripts.smartdoc import ROOT, FRAMES, MANIFEST, OUT
from scripts.evaluate_cv import iou
from src.document_detection import detect_document, detect_legacy
from src.features import decode
from src.preprocessing import preprocess_image


def summary(rows):
    values = np.array([r["iou"] for r in rows])
    latency = [r["ms"] for r in rows]
    return dict(n=len(rows), mean=float(values.mean()), median=float(np.median(values)),
                at50=int(sum(values >= .50)), at80=int(sum(values >= .80)),
                rate50=float(np.mean(values >= .50)), rate80=float(np.mean(values >= .80)),
                failed=sum(bool(r["error"]) for r in rows), uncertain=sum(r["uncertain"] for r in rows),
                mean_ms=float(np.mean(latency)), median_ms=float(np.median(latency)))


def run(split, legacy=False):
    name = "legacy" if legacy else "ranked"
    folder = OUT / "boundaries" / (split + "-" + name + datetime.now().strftime("-%Y%m%d-%H%M%S-%f"))
    folder.mkdir(parents=True)
    manifest = json.loads(MANIFEST.read_text())
    groups = {}
    for r in manifest["records"]:
        if groups.setdefault(r["group"], r["split"]) != r["split"]:
            raise ValueError("Fuite entre partitions")
    rows = []
    detect = detect_legacy if legacy else detect_document
    for r in manifest["records"]:
        if r["split"] != split:
            continue
        img = decode((FRAMES / r["path"]).read_bytes())
        row = dict(path=r["path"], background=r["background"], group=r["group"], iou=0.,
                   method="", predicted=[], error="", uncertain=False, area=0.)
        rows.append(row)
        start = perf_counter()
        try:
            edges = preprocess_image(img)["edges"]
            points, method, _ = detect(img, edges)
        except (ValueError, cv2.error) as exc:
            row["error"] = str(exc)
        row["ms"] = (perf_counter() - start) * 1000
        if row["error"]:
            continue
        h, w = img.shape[:2]
        area = cv2.contourArea(points) / (w * h)
        uncertain = (area < .2 or np.any(points < 4) or np.any(points >= [w - 4, h - 4])
                     or method.startswith("Hough")) if legacy else method != "Ranked contours"
        row.update(method=method, predicted=points.tolist(), area=area, uncertain=bool(uncertain),
                   iou=iou(points, r["corners"]))
    code = {file: hashlib.sha256((ROOT / "src" / file).read_bytes()).hexdigest()
            for file in ("boundaries.py", "document_detection.py", "preprocessing.py")}
    report = dict(code=code, split=split, detector=name, manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                  overall=summary(rows), backgrounds={bg: summary([r for r in rows if r["background"] == bg])
                  for bg in sorted({r["background"] for r in rows})})
    print(folder, report["overall"], [s["at80"] for s in report["backgrounds"].values()])
    (folder / "report.json").write_text(json.dumps(dict(**report, rows=rows), indent=2))
    with (folder / "rows.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if not legacy:
        compare(folder, split, rows, manifest)


def compare(folder, split, rows, manifest):
    baseline = OUT / "vision.json" if split == "test" else next(iter(sorted(folder.parent.glob("validation-legacy-*/report.json"), reverse=True)), None)
    if baseline is None or not baseline.exists():
        print("Comparaison indisponible, référence absente.")
        return
    old = {r["path"]: r for r in json.loads(baseline.read_text())["rows"]}
    truth = {r["path"]: r["corners"] for r in manifest["records"]}
    saved = set()
    for row in rows:
        key = row["background"] + ("-ok" if row["iou"] >= .8 else "-miss")
        if key in saved:
            continue
        saved.add(key)
        path = row["path"]
        img = decode((FRAMES / path).read_bytes())
        panels = []
        for title, info in [("Avant", old[path]), ("Apres", row)]:
            view = img.copy()
            for quad, color in [(truth[path], (255, 200, 0)), (info.get("predicted"), (0, 180, 0))]:
                if quad:
                    cv2.polylines(view, [np.int32(quad)], True, color, 6)
            cv2.putText(view, f"{title}  IoU {info['iou']:.3f}", (30, 80), 0, 2, (0, 0, 255), 4)
            panels.append(cv2.resize(view, (800, 450)))
        if not cv2.imwrite(str(folder / (key + ".jpg")), np.hstack(panels)):
            raise IOError(key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    run(args.split, args.legacy)
