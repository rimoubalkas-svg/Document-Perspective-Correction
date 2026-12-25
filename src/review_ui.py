import json
from hashlib import sha256

import pandas as pd
import streamlit as st

from scripts.review import review
from scripts.smartdoc import OUT, FRAMES
from src.features import decode
from src.quality_model import LABELS, evaluate
from src.review_store import read_sheet, move, resume, photo_path


def render(bundle):
    rows, _, data = read_sheet(OUT)
    n = len(rows)
    done = sum(bool(r["label"]) for r in rows)
    revision = sha256(data).hexdigest()
    i = st.session_state.setdefault("review_index", resume(OUT, rows, data)) % n
    row = rows[i]
    st.subheader("Validation humaine")
    st.progress(done / n, text=f"{done} / {n} photos validées")
    left, right = st.columns([3, 2])
    with left:
        st.caption(f"Photo {i+1} sur {n} · {row['path']}")
        try:
            image = decode(photo_path(FRAMES, row["path"]).read_bytes())
            st.image(image, channels="BGR", width="stretch")
        except (ValueError, OSError):
            st.warning("Photo illisible. Passez à la suivante.")
            image = None
    with right.container(border=True):
        st.markdown("**Votre décision**")
        st.caption("Vérifiez la lisibilité et le cadrage de toute la page. Passez les cas ambigus.")
        choices = ["Qualité acceptable (0)", "Photo à reprendre (1)"]
        chosen = st.radio("Décision", choices, label_visibility="collapsed",
                          key=f"choice_{i}_{revision}", index=LABELS.index(row["label"]) if row["label"] else None)
        if row["label"]:
            st.caption("Décision enregistrée · modification possible")
        if image is not None and bundle:
            with st.expander("Suggestion automatique · facultative"):
                prediction = evaluate(image)["prediction"]
                st.write(choices[LABELS.index(prediction)])
                st.caption("Cette suggestion ne renseigne jamais votre réponse.")
        save = st.button("Valider et suivant", type="primary", width="stretch",
                         disabled=chosen is None or image is None)
        prev, skip = st.columns(2)
        back = prev.button("Précédent", disabled=i == 0, width="stretch")
        forward = skip.button("Passer", width="stretch")
        if save or back or forward:
            action = "save" if save else "back" if back else "skip"
            st.session_state.review_index = move(OUT, data, i, action, LABELS[choices.index(chosen)] if save else None)
            st.rerun()
    st.download_button("Exporter les décisions · CSV", data, "review.csv", "text/csv", on_click="ignore")
    if done == n and bundle:
        if st.button("Évaluer les décisions humaines"):
            review(OUT)
        path = OUT / "manual.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf8"))
            if result.get("revision") == revision and result["run"] == bundle["run"]:
                st.subheader("Évaluation humaine")
                stats = result["metrics"][LABELS[1]]
                st.caption("Classe positive · Photo à reprendre")
                for col, title, key in zip(st.columns(3), ["Précision", "Rappel", "F1"], ["precision", "recall", "f1-score"]):
                    col.metric(title, f"{stats[key]:.1%}")
                st.caption("Matrice de confusion · décisions en lignes et prédictions en colonnes")
                st.table(pd.DataFrame(result["matrix"], index=choices, columns=choices))
