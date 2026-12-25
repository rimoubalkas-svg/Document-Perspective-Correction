from pathlib import Path

import cv2

import streamlit as st

import json
import pandas as pd
from src.features import decode
from src.services import scan
from src.quality_model import evaluate, load, REPORT, LABELS

st.set_page_config(page_title="SmartDoc AI", layout="wide")
st.html(Path(__file__).with_name("scanner.css"))

METHODS = {
    "Ranked contours": "Contours classés par géométrie et contraste",
    "Uncertain contours": "Contours à vérifier",
    "Original contours": "Contours d’origine",
    "Enhanced contours": "Contours renforcés",
    "Threshold contours": "Contours après seuillage",
    "Hough approximate rectangle": "Rectangle estimé par la transformée de Hough",
}


def invalidate_scan():
    st.session_state.pop("scan", None)


def preview(image):
    st.image(image, channels="BGR" if image.ndim == 3 else "RGB", width="stretch")


def dimensions(image):
    return f"{image.shape[1]} × {image.shape[0]} px"


def show_results(image, result, mode, debug):
    with st.container(key="results", border=True):
        st.subheader("Résultats de la numérisation")
        for col, label, value in zip(
            st.columns(3),
            ("Durée du traitement", "Document corrigé", "Segments de Hough"),
            (f"{result['latency_ms']:.0f} ms", dimensions(result["corrected"]), result["count"]),
        ):
            col.metric(label, value, border=True)

        if result["uncertain"]:
            st.warning("Les coins semblent incertains. Vérifiez le tracé vert dans l’onglet « Détection ».")

        comparison, detection, rendering = st.tabs(["Comparaison", "Détection", "Rendu final"])
        with comparison:
            before, after, gray = st.columns(3)
            with before:
                st.markdown("**Avant** · Photo d’origine")
                preview(image)
            with after:
                st.markdown("**Après** · Perspective corrigée")
                preview(result["corrected"])
            with gray:
                st.markdown("**Niveaux de gris**")
                preview(result["gray"])
        with detection:
            st.markdown(f'**Quatre coins détectés** · {METHODS[result["method"]]}')
            st.caption("TL et TR indiquent les coins supérieurs gauche et droit, BL et BR les coins inférieurs gauche et droit.")
            preview(result["detected"])
        with rendering:
            st.markdown(f"**Document numérisé** · {mode}")
            preview(result["final"])

        for col, title, data, name in zip(
            st.columns(2),
            ("Document corrigé · PNG", "Rendu final · PNG"),
            result["downloads"],
            ("corrected_document.png", "enhanced_scan.png"),
        ):
            col.download_button(title, data, file_name=name, mime="image/png",
                                icon=":material/download:", type="primary",
                                width="stretch", on_click="ignore")

    with st.expander("Étapes du traitement et matrice de transformation", expanded=debug):
        if debug:
            steps = result["steps"]
            for tab, frame in zip(st.tabs(list(steps)), steps.values()):
                with tab:
                    preview(frame)
        else:
            st.caption("Activez « Afficher le prétraitement » dans les réglages pour voir les images intermédiaires.")
        st.markdown("**Matrice de transformation**")
        st.table(result["matrix"])


def quality_panel(result):
    st.subheader("Analyse de qualité")
    label = result["prediction"]
    if label is None:
        st.info("Modèle non entraîné · Seules les mesures sont disponibles.")
    elif label == LABELS[0]:
        st.success("Modèle · Qualité acceptable. Vérifiez le cadrage avant de conserver le scan.")
    else:
        st.warning("Modèle · Nouvelle prise de vue recommandée.")
    if label:
        st.caption("Avis indicatif · Apprentissage sur des dégradations simulées. Vérifiez la lisibilité du texte et les quatre coins.")
    st.caption(f"Mesures et prédiction éventuelle en {result['latency_ms']:.1f} ms")
    labels = ["Netteté", "Luminosité", "Contraste", "Pixels sombres", "Pixels clairs"]
    for i, (col, name, value) in enumerate(zip(st.columns(5), labels, result["features"].values())):
        col.metric(name, f"{value:.1f}" if i < 3 else f"{value:.1%}")
    st.markdown("**Conseils fondés sur les mesures et le cadrage**")
    for message in result["recommendations"] or ["Aucune anomalie relevée par les seuils indicatifs."]:
        st.write(message)


def evaluation(bundle):
    st.subheader("Évaluation du modèle")
    report = json.loads(REPORT.read_text(encoding="utf8")) if REPORT.exists() else {}
    if not bundle or bundle["run"] != report.get("run"):
        st.info("Aucune évaluation associée. Préparez les données puis entraînez le modèle.")
        return
    st.warning("Étiquettes synthétiques. Ces résultats ne mesurent pas la qualité sur des photos annotées par des humains.")
    meta = report.get("metadata", {})
    if "dataset" in meta:
        st.write(meta["dataset"])
        st.caption("Classe positive · Photo à reprendre. Les documents de test sont absents de l’entraînement.")
        st.write("Test sur " + str(len(meta["groups"]["test"])) + " documents distincts.")
    classes = ["Acceptable", "À reprendre"]
    st.table(pd.DataFrame({title: [report[key][label] for label in LABELS]
                           for key, title in [("train", "Entraînement"), ("validation", "Validation"), ("test", "Test")] if key in report}, index=classes))
    st.caption("F1 de la classe « Photo à reprendre » · dégradations synthétiques")
    st.bar_chart(pd.DataFrame({"F1": [v["metrics"][LABELS[1]]["f1-score"] for v in report["scores"].values()]},
                              index=list(report["scores"])), color="#078B45", horizontal=True, height=155)
    for name, score in report["scores"].items():
        with st.container(border=True):
            st.subheader(name)
            st.metric("Exactitude sur le test synthétique", f"{score['metrics']['accuracy']:.1%}")
            if score.get("p95_ms"):
                st.caption(f"Médiane · {score['median_ms']:.3f} ms · 95ᵉ centile · {score['p95_ms']:.3f} ms")
            st.caption(f"Prédiction moyenne par image · {score['latency_ms']:.3f} ms")
            table = pd.DataFrame([score["metrics"][key] for key in LABELS], index=classes)
            table.columns = ["Précision", "Rappel", "F1", "Effectif"]
            st.table(table.round(3))
            st.caption("Matrice de confusion · classes attendues en lignes et prédites en colonnes")
            st.table(pd.DataFrame(score["matrix"], index=classes, columns=classes))


    vision = REPORT.parents[1] / "smartdoc/vision.json"
    if "dataset" in meta and vision.exists():
        reports = sorted((vision.parent / "boundaries").glob("test-ranked-*/report.json"))
        cv = json.loads(vision.read_text())
        if reports:
            current = json.loads(reports[-1].read_text())
            if current["manifest_sha256"] == meta["manifest_sha256"]:
                stats = current["overall"]
                st.subheader("Détection sur les photos originales")
                st.metric("Recouvrement d’au moins 80 %", f"{stats['at80']} / {stats['n']}")
                st.caption(f"Intersection sur union moyenne · {stats['mean']:.3f} · "
                           f"Médiane · {stats['median']:.3f} · {stats['uncertain']} alertes")
                st.caption("Taux de détection par fond · IoU ≥ 0,80")
                st.bar_chart(pd.DataFrame({"Réussite (%)": [100 * v["rate80"] for v in current["backgrounds"].values()]},
                                          index=[f"Fond {j+1}" for j in range(len(current["backgrounds"]))]),
                             color="#078B45", height=220)
                st.caption("Vérifiez les quatre coins même en l’absence d’alerte.")
                return
        if cv.get("manifest_sha256") == meta["manifest_sha256"]:
            st.subheader("Détection historique sur les photos originales")
            st.metric("Recouvrement d’au moins 80 %", f"{cv['successes']} / {cv['n']}")
            st.caption(f"Intersection sur union moyenne · {cv['mean_iou']:.3f}")


def workspace():
    bundle = load()
    views = ["Tableau de bord", "Scanner intelligent", "Analyse de qualité",
             "Pipeline de traitement", "Évaluation du modèle", "Validation humaine"]
    with st.sidebar:
        st.html('<div class="lab">EMSI &nbsp; / &nbsp; Vision par ordinateur</div>')
        view = st.radio("Navigation", views)
        st.caption("Modèle disponible" if bundle else "Modèle non entraîné")
        st.header("Réglages du scanner")
        page = st.selectbox("Format du document", ["A4 portrait", "Dimensions automatiques"],
                            on_change=invalidate_scan)
        mode = st.selectbox("Rendu final", ["Niveaux de gris", "Noir et blanc", "Couleurs d’origine"],
                            on_change=invalidate_scan)
        st.divider()
        st.markdown("**Détection des contours**")
        low = st.slider("Seuil bas de Canny", 0, 255, 50, on_change=invalidate_scan)
        high = st.slider("Seuil haut de Canny", 0, 255, 150, on_change=invalidate_scan)
        debug = st.checkbox("Afficher le prétraitement")
        st.divider()
        st.caption(":material/lock: Traitement local avec OpenCV. Aucune image n’est envoyée à un service externe.")

    st.html(f"""
    <section class="hero">
      <div><span>{view}</span>
      <h1>SmartDoc AI</h1>
      <p>Détectez les quatre coins de votre document, redressez la perspective et exportez le résultat en PNG.</p></div>
      <div class="scanner" aria-hidden="true"><div class="sheet"><i></i></div><b></b></div>
    </section>
    """)

    if view == views[0]:
        for col, title, description in zip(st.columns(3),
                ["01 · Cadrer", "02 · Analyser", "03 · Exporter"],
                ["Laissez une marge autour de la feuille.", "Contrôlez la netteté et l’exposition.",
                 "Vérifiez les coins puis téléchargez le PNG."]):
            with col.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(description)

    if view in views[4:]:
        st.html("<style>.st-key-upload{display:none}</style>")
    with st.container(key="upload", border=True):
        st.subheader("Importer une photo")
        st.caption("JPEG ou PNG · 10 Mio maximum · Laissez une marge autour des quatre coins.")
        upload = st.file_uploader("Photo du document", type=["jpg", "jpeg", "png"], max_upload_size=10,
                                  label_visibility="collapsed", on_change=invalidate_scan)
        start = st.button("Analyser et numériser", icon=":material/document_scanner:",
                          type="primary", width="stretch", disabled=upload is None or low >= high or view == views[4])
    if view == views[5]:
        try:
            from src.review_ui import render
            render(bundle)
        except OSError:
            st.info("Validation indisponible. Vérifiez le dossier SmartDoc et les droits d’accès.")
        except (ValueError, KeyError, TypeError) as error:
            st.warning(f"Validation indisponible · {error}")
        return
    if low >= high:
        st.warning("Le seuil bas doit être inférieur au seuil haut.")
    if view == views[4]:
        evaluation(bundle)
        return
    if upload is None:
        if view == views[3]:
            st.info("Importez une photo pour explorer les étapes du traitement.")
        return
    try:
        image = decode(upload.getvalue())
    except ValueError as error:
        st.error(str(error))
        return

    if start:
        invalidate_scan()
        try:
            with st.spinner("Détection des coins et correction de la perspective…"):
                page_format = "a4_portrait" if page == "A4 portrait" else "auto"
                st.session_state.scan = scan(image, page_format, mode, low, high)
        except ValueError:
            quality_panel(evaluate(image, True))
            st.error("Impossible de repérer quatre coins distincts. Essayez un fond plus contrasté ou ajustez les seuils de Canny.")
        except (cv2.error, RuntimeError, MemoryError):
            st.error("La numérisation a échoué. Réessayez avec une photo de plus petite taille.")

    result = st.session_state.get("scan")
    if view == views[2]:
        quality_panel(evaluate(image, bool(result and result["uncertain"])))
        if not result:
            st.caption("Lancez la numérisation pour vérifier le cadrage.")
        preview(result["detected"] if result else image)
    elif result:
        if view != views[3]:
            quality_panel(evaluate(image, result["uncertain"]))
        show_results(image, result, mode, debug or view == views[3])
    else:
        st.markdown(f"**Aperçu de la photo** · {dimensions(image)}")
        preview(image)


workspace()
st.html("<footer class='credits'>Projet 11 · Vision par ordinateur et développement d’applications intelligentes | Rim Oubalkas &amp; Ikram Oubalkas | EMSI | 2026–2027</footer>")
