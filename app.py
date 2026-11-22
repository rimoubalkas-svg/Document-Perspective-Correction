
import cv2
import numpy as np
import streamlit as st

from src.preprocessing import preprocess_image
from src.document_detection import (
    detect_document,
    detect_hough_lines,
    draw_document_corners
)
from src.perspective import (
    correct_perspective,
    enhance_document,
    enhance_grayscale
)


st.set_page_config(
    page_title="Smart Document Scanner",
    page_icon="📄",
    layout="wide"
)


def to_rgb(image):
    return cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )


def encode_png(image):
    success, data = cv2.imencode(
        ".png", image
    )

    if not success:
        raise ValueError("Unable to encode PNG.")

    return data.tobytes()


def load_uploaded_image(uploaded_file):
    data = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        data, cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Invalid image file.")

    return image


st.title("📄 Smart Document Scanner")

st.write(
    "Automatic document detection, perspective "
    "correction and image enhancement using OpenCV."
)

with st.sidebar:
    st.header("Scanner Settings")

    page_label = st.selectbox(
        "Document format",
        [
            "A4 Portrait",
            "Automatic dimensions"
        ]
    )

    page_format = (
        "a4_portrait"
        if page_label == "A4 Portrait"
        else "auto"
    )

    scan_mode = st.selectbox(
        "Scan enhancement",
        [
            "Grayscale",
            "Black and White",
            "Original Colors"
        ]
    )

    low = st.slider(
        "Canny lower threshold",
        0, 255, 50
    )

    high = st.slider(
        "Canny upper threshold",
        0, 255, 150
    )

    show_debug = st.checkbox(
        "Show preprocessing",
        value=False
    )

    st.divider()
    st.write("Python + OpenCV + Streamlit")


uploaded_file = st.file_uploader(
    "Upload your document photo",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:
    try:
        image = load_uploaded_image(
            uploaded_file
        )

        st.subheader("Original Image")
        st.image(
            to_rgb(image),
            width="stretch"
        )

        if st.button(
            "Scan Document",
            type="primary"
        ):
            with st.spinner(
                "Correcting document perspective..."
            ):
                processed = preprocess_image(
                    image,
                    canny_low=low,
                    canny_high=high
                )

                hough_image, count = detect_hough_lines(
                    processed["edges"],
                    image
                )

                corners, method, diagnostics = (
                    detect_document(
                        image,
                        processed["edges"]
                    )
                )

                detected = draw_document_corners(
                    image,
                    corners
                )

                corrected, matrix = (
                    correct_perspective(
                        image,
                        corners,
                        page_format=page_format
                    )
                )

                if scan_mode == "Grayscale":
                    final = enhance_grayscale(
                        corrected
                    )
                elif scan_mode == "Black and White":
                    final = enhance_document(
                        corrected
                    )
                else:
                    final = corrected.copy()

            st.success("Document corrected successfully!")

            st.write(
                f"**Detection method:** {method}"
            )

            st.write(
                f"**Hough lines:** {count}"
            )

            if method == "Hough approximate rectangle":
                st.warning(
                    "Corner detection was approximate. "
                    "Verify the green border."
                )

            st.subheader("Detected Document")

            st.image(
                to_rgb(detected),
                width="stretch"
            )

            st.subheader("Correction Results")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Perspective Corrected**")

                st.image(
                    to_rgb(corrected),
                    width="stretch"
                )

                st.download_button(
                    "Download Corrected Image",
                    encode_png(corrected),
                    file_name="corrected_document.png",
                    mime="image/png"
                )

            with col2:
                st.markdown("**Enhanced Scan**")

                if final.ndim == 3:
                    display_final = to_rgb(final)
                else:
                    display_final = final

                st.image(
                    display_final,
                    width="stretch"
                )

                st.download_button(
                    "Download Enhanced Scan",
                    encode_png(final),
                    file_name="enhanced_scan.png",
                    mime="image/png"
                )

            st.subheader("Transformation Matrix")

            st.dataframe(
                matrix,
                use_container_width=True
            )

            if show_debug:
                st.subheader("Processing Details")

                tabs = st.tabs([
                    "Grayscale",
                    "Gaussian",
                    "Canny",
                    "Hough",
                    "Enhanced Edges"
                ])

                images = [
                    processed["grayscale"],
                    processed["blurred"],
                    processed["edges"],
                    to_rgb(hough_image),
                    diagnostics["enhanced_edges"]
                ]

                for tab, debug_image in zip(
                    tabs, images
                ):
                    with tab:
                        st.image(
                            debug_image,
                            width="stretch"
                        )

    except Exception as error:
        st.error(
            f"Processing error: {error}"
        )

else:
    st.info(
        "Upload a JPG or PNG image to begin."
    )


st.divider()

st.caption(
    "Project 11 — Document Perspective Correction"
)
