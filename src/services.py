from time import perf_counter

import cv2
import numpy as np

from src.perspective import calculate_dimensions
from src.preprocessing import preprocess_image
from src.document_detection import detect_document, detect_hough_lines, draw_document_corners
from src.perspective import correct_perspective, enhance_document, enhance_grayscale


def encode_png(image):
    success, data = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Échec de l’encodage PNG.")
    return data.tobytes()


def scan(image, page_format, mode, low, high):
    start = perf_counter()
    processed = preprocess_image(image, canny_low=low, canny_high=high)
    if np.ptp(processed["grayscale"]) == 0:
        raise ValueError("Image uniforme.")
    hough, count = detect_hough_lines(processed["edges"], image)
    corners, method, diagnostics = detect_document(image, processed["edges"])
    w, h = calculate_dimensions(corners, page_format)
    if w * h > 20_000_000:
        raise ValueError("Résolution excessive.")
    uncertain = method != "Ranked contours"
    threshold = diagnostics.get("threshold")
    if threshold is None:
        smooth = cv2.bilateralFilter(processed["grayscale"], 9, 75, 75)
        threshold = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    detected = draw_document_corners(image, corners)
    corrected, matrix = correct_perspective(image, corners, page_format=page_format)
    gray = enhance_grayscale(corrected)
    if mode == "Niveaux de gris":
        final = gray
    elif mode == "Noir et blanc":
        final = enhance_document(corrected)
    else:
        final = corrected.copy()

    return {
        "corners": corners, "method": method, "count": count, "detected": detected, "matrix": matrix,
        "corrected": corrected, "final": final,
        "downloads": (encode_png(corrected), encode_png(final)),
        "gray": gray, "uncertain": bool(uncertain),
        "latency_ms": (perf_counter() - start) * 1000,
        "steps": {
            "Original": image,
            "Niveaux de gris": processed["grayscale"],
            "Flou gaussien": processed["blurred"],
            "Contours de Canny": processed["edges"],
            "Segments de Hough": hough,
            "Seuillage": threshold,
            "Contours renforcés": diagnostics["enhanced_edges"],
        },
    }
