from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.preprocessing import preprocess_image
from src.document_detection import detect_document, detect_hough_lines, draw_document_corners
from src.perspective import correct_perspective, enhance_document, enhance_grayscale


st.set_page_config(page_title="Smart Document Scanner", layout="wide")
st.html(Path(__file__).with_name("scanner.css"))

METHODS = {
    "Original contours": "Contours d’origine",
    "Enhanced contours": "Contours renforcés",
    "Threshold contours": "Contours après seuillage",
    "Hough approximate rectangle": "Rectangle estimé par la transformée de Hough",
}


def invalidate_scan():
    st.session_state.pop("scan", None)


def encode_png(image):
    success, data = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Échec de l’encodage PNG.")
    return data.tobytes()


def preview(image):
    st.image(image, channels="BGR" if image.ndim == 3 else "RGB", width="stretch")


def scan(image, page_format, mode, low, high):
    processed = preprocess_image(image, canny_low=low, canny_high=high)
    hough, count = detect_hough_lines(processed["edges"], image)
    corners, method, diagnostics = detect_document(image, processed["edges"])
    detected = draw_document_corners(image, corners)
    corrected, matrix = correct_perspective(image, corners, page_format=page_format)
    if mode == "Niveaux de gris":
        final = enhance_grayscale(corrected)
    elif mode == "Noir et blanc":
        final = enhance_document(corrected)
    else:
        final = corrected.copy()

    return {
        "method": method, "count": count, "detected": detected, "matrix": matrix,
        "corrected": corrected, "final": final,
        "downloads": (encode_png(corrected), encode_png(final)),
        "steps": {
            "Niveaux de gris": processed["grayscale"],
            "Flou gaussien": processed["blurred"],
            "Contours de Canny": processed["edges"],
            "Segments de Hough": hough,
            "Contours renforcés": diagnostics["enhanced_edges"],
        },
    }


def dimensions(image):
    return f"{image.shape[1]} × {image.shape[0]} px"


def show_results(image, result, mode, debug):
    with st.container(key="results", border=True):
        st.subheader("Résultats de la numérisation")
        for col, label, value in zip(
            st.columns(3),
            ("Photo d’origine", "Document corrigé", "Segments de Hough"),
            (dimensions(image), dimensions(result["corrected"]), result["count"]),
        ):
            col.metric(label, value, border=True)

        if result["method"] == "Hough approximate rectangle":
            st.warning("Les coins sont estimés. Vérifiez le tracé vert dans l’onglet « Détection ».")

        comparison, detection, rendering = st.tabs(["Comparaison", "Détection", "Rendu final"])
        with comparison:
            before, after = st.columns(2)
            with before:
                st.markdown("**Avant** · Photo d’origine")
                preview(image)
            with after:
                st.markdown("**Après** · Perspective corrigée")
                preview(result["corrected"])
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


def workspace():
    with st.sidebar:
        st.html('<div class="lab">EMSI &nbsp; / &nbsp; Vision par ordinateur</div>')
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

    st.html("""
    <section class="hero">
      <div><span>Vision par ordinateur</span>
      <h1>Smart Document Scanner</h1>
      <p>Détectez les quatre coins de votre document, redressez la perspective et exportez le résultat en PNG.</p></div>
      <div class="scanner" aria-hidden="true"><div class="sheet"><i></i></div><b></b></div>
    </section>
    """)

    with st.container(key="upload", border=True):
        st.subheader("Importer une photo")
        st.caption("Choisissez une photo nette sur un fond contrasté, avec les quatre coins bien visibles.")
        upload = st.file_uploader("Photo du document", type=["jpg", "jpeg", "png"],
                                  label_visibility="collapsed", on_change=invalidate_scan)
        start = st.button("Numériser le document", icon=":material/document_scanner:",
                          type="primary", width="stretch", disabled=upload is None)
    if upload is None:
        return
    try:
        image = cv2.imdecode(np.frombuffer(upload.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError
    except (cv2.error, ValueError):
        st.error("Impossible de lire cette image. Choisissez un fichier JPG, JPEG ou PNG valide.")
        return

    if start:
        invalidate_scan()
        try:
            with st.spinner("Détection des coins et correction de la perspective…"):
                page_format = "a4_portrait" if page == "A4 portrait" else "auto"
                st.session_state.scan = scan(image, page_format, mode, low, high)
        except ValueError:
            st.error("Impossible de repérer quatre coins distincts. Essayez un fond plus contrasté ou ajustez les seuils de Canny.")
        except (cv2.error, RuntimeError, MemoryError):
            st.error("La numérisation a échoué. Réessayez avec une photo de plus petite taille.")

    if "scan" in st.session_state:
        show_results(image, st.session_state.scan, mode, debug)
    else:
        st.markdown(f"**Aperçu de la photo** · {dimensions(image)}")
        preview(image)


workspace()
st.html("<footer class='credits'>Projet 11 — Correction de la perspective d’un document | Rim Oubalkas &amp; Ikram Oubalkas | EMSI | 2026–2027</footer>")
