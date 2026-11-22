
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing import load_image, preprocess_image
from src.document_detection import (
    detect_document,
    draw_document_corners
)


INPUT_PATH = Path("data/raw/document.jpg")
OUTPUT_DIR = Path("results")

# A4 portrait at approximately 150 DPI
A4_WIDTH = 1240
A4_HEIGHT = 1754


def calculate_dimensions(corners, page_format="auto"):
    """
    Calculate document dimensions.

    auto: estimate dimensions from detected corners.
    a4_portrait: preserve A4 portrait proportions.
    """
    if page_format == "a4_portrait":
        return A4_WIDTH, A4_HEIGHT

    if page_format != "auto":
        raise ValueError("Unsupported page format.")

    tl, tr, br, bl = np.asarray(
        corners, dtype=np.float32
    ).reshape(4, 2)

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)

    width = max(
        1, int(round(max(width_top, width_bottom)))
    )
    height = max(
        1, int(round(max(height_left, height_right)))
    )

    return width, height


def clean_borders(image, border_percent=0.005):
    """
    Replace a narrow border with white pixels.

    Useful for removing dark interpolation artifacts.
    """
    result = image.copy()
    height, width = result.shape[:2]

    bx = max(1, int(width * border_percent))
    by = max(1, int(height * border_percent))

    result[:by, :] = 255
    result[-by:, :] = 255
    result[:, :bx] = 255
    result[:, -bx:] = 255

    return result


def correct_perspective(
    image,
    corners,
    page_format="auto"
):
    """
    Correct perspective using a homography.

    page_format:
        auto
        a4_portrait
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    source = np.asarray(
        corners, dtype=np.float32
    ).reshape(4, 2)

    if not np.isfinite(source).all():
        raise ValueError("Invalid corner coordinates.")

    width, height = calculate_dimensions(
        source, page_format
    )

    if width < 20 or height < 20:
        raise ValueError("Document dimensions are too small.")

    destination = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ],
        dtype=np.float32
    )

    matrix = cv2.getPerspectiveTransform(
        source,
        destination
    )

    corrected = cv2.warpPerspective(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    corrected = clean_borders(corrected)

    return corrected, matrix


def enhance_document(image):
    """
    Create a cleaner black-and-white document scan.

    Uses mild smoothing and Otsu thresholding
    instead of aggressive adaptive thresholding.
    """
    if image is None or image.size == 0:
        raise ValueError("Empty image.")

    if image.ndim == 3:
        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )
    else:
        gray = image.copy()

    # Gentle noise reduction
    smooth = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    # Automatic global threshold
    _, binary = cv2.threshold(
        smooth,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    binary = clean_borders(
        binary,
        border_percent=0.005
    )

    return binary


def enhance_grayscale(image):
    """
    Create a readable grayscale scan without
    forcing every pixel to pure black or white.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )
    else:
        gray = image.copy()

    clahe = cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(8, 8)
    )

    improved = clahe.apply(gray)

    return clean_borders(improved)


def main():
    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    print(
        "=== PROJECT 11: IMPROVED PERSPECTIVE CORRECTION ==="
    )

    image = load_image(INPUT_PATH)
    processed = preprocess_image(image)

    corners, method, _ = detect_document(
        image,
        processed["edges"]
    )

    print(f"Detection method: {method}")

    # A4 portrait for your project document
    corrected, matrix = correct_perspective(
        image,
        corners,
        page_format="a4_portrait"
    )

    scanned = enhance_document(corrected)
    grayscale = enhance_grayscale(corrected)

    detected = draw_document_corners(
        image,
        corners
    )

    outputs = {
        "detected_corners.png": detected,
        "corrected_document.png": corrected,
        "scanned_document.png": scanned,
        "grayscale_document.png": grayscale
    }

    for filename, result in outputs.items():
        output_path = OUTPUT_DIR / filename

        if not cv2.imwrite(
            str(output_path), result
        ):
            raise IOError(
                f"Failed to save {output_path}"
            )

        print(f"Saved: {output_path}")

    np.savetxt(
        OUTPUT_DIR / "transformation_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%.8f"
    )

    height, width = corrected.shape[:2]

    print("\nTransformation matrix:")
    print(matrix)

    print(
        f"\nCorrected dimensions: {width} x {height}"
    )

    print("\nImage enhancement completed successfully!")

    if method == "Hough approximate rectangle":
        print(
            "WARNING: Approximate corners used. "
            "Check output alignment."
        )


if __name__ == "__main__":
    main()
