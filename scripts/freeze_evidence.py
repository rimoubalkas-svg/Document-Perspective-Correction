"""Export local demonstration evidence without modifying experiment results."""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.smartdoc import FRAMES, MANIFEST, OUT
from src.features import decode
from src.quality_model import REPORT, ROOT, evaluate
from src.services import scan


def export():
    target = ROOT / "artifacts/freeze"
    target.mkdir(exist_ok=True, parents=True)
    records = json.loads(MANIFEST.read_text())["records"]
    predictions = []
    for bg in sorted({r["background"] for r in records}):
        row = next(r for r in records if r["split"] == "validation" and r["background"] == bg)
        img = decode((FRAMES / row["path"]).read_bytes())
        predictions.append(dict(path=row["path"], **evaluate(img)))
        if bg == "background01":
            result = scan(img, "a4_portrait", "Niveaux de gris", 50, 150)
            for name, frame in {"original": img, "corners": result["detected"], "gray": result["gray"],
                                "color": result["corrected"], "edges": result["steps"]["Contours de Canny"],
                                "hough": result["steps"]["Segments de Hough"]}.items():
                if not cv2.imwrite(str(target / (name + ".png")), frame):
                    raise IOError(name)
    (target / "predictions.json").write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf8")
    old = json.loads((OUT / "vision.json").read_text())
    new = json.loads(sorted(OUT.glob("boundaries/test-ranked-*/report.json"))[-1].read_text())
    assert old["manifest_sha256"] == new["manifest_sha256"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (label, report) in enumerate([("Initial", old), ("Amélioré", new)]):
        values = [100 * np.mean([r["iou"] >= .8 for r in report["rows"] if r["background"] == bg])
                  for bg in sorted(new["backgrounds"])]
        bars = ax.bar(np.arange(len(values)) + (i-.5)*.36, values, .36, label=label, color=["#7C9589", "#078B45"][i])
        ax.bar_label(bars, fmt="%.1f")
    ax.set_xticks(np.arange(5), [f"Fond {i+1}" for i in range(5)])
    ax.set_ylim(0, 130)
    ax.set_title("Détection sur les photos de test · IoU ≥ 0,80 (%)")
    ax.legend(ncol=2, loc="upper center")
    fig.savefig(target / "comparison.png", dpi=160, bbox_inches="tight")
    report = json.loads(REPORT.read_text(encoding="utf8"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (name, score) in zip(axes, report["scores"].items()):
        ax.imshow(score["matrix"], cmap="Greens")
        for (y, x), value in np.ndenumerate(score["matrix"]):
            ax.text(x, y, str(value), ha="center", color="white" if value else "black")
        ax.set(title=name, xlabel="Prédiction", ylabel="Classe simulée")
        ax.set_xticks([0, 1], ["Acceptable", "À reprendre"])
        ax.set_yticks([0, 1], ["Acceptable", "À reprendre"])
    fig.suptitle("Qualité · variantes synthétiques uniquement")
    fig.tight_layout()
    fig.savefig(target / "matrices.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    export()
