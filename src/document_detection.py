
from pathlib import Path

import cv2
import numpy as np

from src.boundaries import order_points, ranked
from src.preprocessing import load_image, preprocess_image


OUTPUT_DIR = Path("data/processed")
INPUT_PATH = Path("data/raw/document.jpg")


def _legacy_order(points):
    """Return corners in TL, TR, BR, BL order."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)

    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).ravel()

    ordered = np.array([
        pts[np.argmin(sums)],
        pts[np.argmin(diffs)],
        pts[np.argmax(sums)],
        pts[np.argmax(diffs)]
    ], dtype=np.float32)

    if len(np.unique(ordered, axis=0)) != 4:
        raise ValueError("Unable to order four distinct corners.")

    return ordered


def detect_hough_lines(edges, original):
    """Detect and visualize Hough line segments."""
    output = original.copy()

    h, w = edges.shape[:2]

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=60,
        minLineLength=max(30, int(min(h, w) * 0.08)),
        maxLineGap=25
    )

    count = 0

    if lines is not None:
        lines = np.asarray(lines).reshape(-1, 4)

        for x1, y1, x2, y2 in lines:
            cv2.line(
                output,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (255, 0, 0),
                2
            )
            count += 1

    return output, count


def valid_quad(points, image_shape):
    """Check whether four points form a plausible document."""
    h, w = image_shape[:2]

    points = np.asarray(points, dtype=np.float32).reshape(4, 2)

    contour = points.reshape(-1, 1, 2)

    area = cv2.contourArea(contour)

    if area < h * w * 0.05:
        return False

    if not cv2.isContourConvex(contour):
        return False

    if np.any(points[:, 0] < 0) or np.any(points[:, 0] >= w):
        return False

    if np.any(points[:, 1] < 0) or np.any(points[:, 1] >= h):
        return False

    return True


def find_quadrilateral(edges, image_shape):
    """Try contour and convex-hull approximations."""
    h, w = image_shape[:2]

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    for contour in contours[:40]:
        if cv2.contourArea(contour) < h * w * 0.05:
            continue

        for candidate in [contour, cv2.convexHull(contour)]:
            perimeter = cv2.arcLength(candidate, True)

            for factor in [0.015, 0.02, 0.03, 0.04, 0.06]:
                polygon = cv2.approxPolyDP(
                    candidate,
                    factor * perimeter,
                    True
                )

                if len(polygon) != 4:
                    continue

                points = polygon.reshape(4, 2)

                if valid_quad(points, image_shape):
                    try:
                        return _legacy_order(points)
                    except ValueError:
                        continue

    return None


def detect_legacy(image, edges):
    """
    Find a document quadrilateral using multiple strategies.

    Returns:
        corners, method, diagnostic_images
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Strong smoothing reduces internal text contours.
    smooth = cv2.bilateralFilter(gray, 9, 75, 75)

    enhanced_edges = cv2.Canny(smooth, 30, 110)

    combined = cv2.bitwise_or(edges, enhanced_edges)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (7, 7)
    )

    closed = cv2.morphologyEx(
        combined,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=3
    )

    diagnostics = {
        "enhanced_edges": enhanced_edges,
        "closed_edges": closed
    }

    # Method 1: Original Canny edges.
    corners = find_quadrilateral(edges, image.shape)

    if corners is not None:
        return corners, "Original contours", diagnostics

    # Method 2: Enhanced, connected edges.
    corners = find_quadrilateral(closed, image.shape)

    if corners is not None:
        return corners, "Enhanced contours", diagnostics

    # Method 3: Thresholding for light documents.
    threshold = cv2.threshold(
        smooth,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    diagnostics["threshold"] = threshold

    for binary in [threshold, cv2.bitwise_not(threshold)]:
        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        contours = sorted(
            contours,
            key=cv2.contourArea,
            reverse=True
        )

        for contour in contours[:10]:
            if cv2.contourArea(contour) < image.shape[0] * image.shape[1] * 0.08:
                continue

            hull = cv2.convexHull(contour)
            perimeter = cv2.arcLength(hull, True)

            for factor in [0.02, 0.04, 0.06, 0.08]:
                polygon = cv2.approxPolyDP(
                    hull, factor * perimeter, True
                )

                if len(polygon) == 4:
                    points = polygon.reshape(4, 2)

                    if valid_quad(points, image.shape):
                        try:
                            return (
                                _legacy_order(points),
                                "Threshold contours",
                                diagnostics
                            )
                        except ValueError:
                            continue

    # Method 4: Approximate rectangle using Hough segments.
    # This fallback does NOT guarantee exact paper corners.
    lines = cv2.HoughLinesP(
        closed,
        1,
        np.pi / 180,
        threshold=70,
        minLineLength=max(40, min(image.shape[:2]) // 5),
        maxLineGap=30
    )

    if lines is not None:
        segments = np.asarray(lines).reshape(-1, 4)

        lengths = np.hypot(
            segments[:, 2] - segments[:, 0],
            segments[:, 3] - segments[:, 1]
        )

        if len(lengths) >= 4:
            selected = segments[
                lengths >= np.percentile(lengths, 75)
            ]

            endpoints = selected.reshape(-1, 2).astype(np.float32)

            if len(endpoints) >= 4:
                rect = cv2.minAreaRect(endpoints)
                points = cv2.boxPoints(rect)

                if valid_quad(points, image.shape):
                    try:
                        return (
                            _legacy_order(points),
                            "Hough approximate rectangle",
                            diagnostics
                        )
                    except ValueError:
                        pass

    raise ValueError(
        "Automatic detection failed. "
        "Check closed_edges.png and ensure all four "
        "corners of the document are visible."
    )


def detect_document(image, edges):
    result = ranked(image, edges)
    if result is not None:
        return result
    corners, method, diagnostics = detect_legacy(image, edges)
    h, w = image.shape[:2]
    if cv2.contourArea(corners) > .96 * h * w or np.ptp(image) == 0:
        raise ValueError("Contour du cadre uniquement.")
    return order_points(corners), method, diagnostics


def draw_document_corners(image, corners):
    """Visualize quadrilateral and corners."""
    output = image.copy()

    points = np.round(corners).astype(np.int32)

    cv2.polylines(
        output,
        [points],
        True,
        (0, 255, 0),
        4
    )

    labels = ["TL", "TR", "BR", "BL"]

    for label, (x, y) in zip(labels, points):
        cv2.circle(
            output, (int(x), int(y)),
            10, (0, 0, 255), -1
        )

        text_x = max(0, min(int(x) + 12, image.shape[1] - 65))
        text_y = max(25, min(int(y) - 12, image.shape[0] - 10))

        cv2.putText(
            output,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    return output


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PROJECT 11: DOCUMENT DETECTION ===")

    image = load_image(INPUT_PATH)

    results = preprocess_image(image)

    hough_image, count = detect_hough_lines(
        results["edges"], image
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "hough_lines.png"),
        hough_image
    )

    print(f"Hough lines detected: {count}")

    try:
        corners, method, diagnostics = detect_document(
            image, results["edges"]
        )
    except ValueError as error:
        print(f"\nDetection failed: {error}")
        return

    for name, diagnostic in diagnostics.items():
        cv2.imwrite(
            str(OUTPUT_DIR / f"{name}.png"),
            diagnostic
        )

    detected = draw_document_corners(image, corners)

    cv2.imwrite(
        str(OUTPUT_DIR / "detected_document.png"),
        detected
    )

    print(f"\nDetection method: {method}")

    for label, point in zip(
        ["Top-left", "Top-right", "Bottom-right", "Bottom-left"],
        corners
    ):
        print(f"{label}: {point}")

    print("\nSaved: data/processed/detected_document.png")
    print("Document detection completed successfully!")

    if method == "Hough approximate rectangle":
        print(
            "WARNING: Corners are approximate. "
            "Visually verify them before perspective correction."
        )


if __name__ == "__main__":
    main()
