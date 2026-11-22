
import cv2
import numpy as np
import pytest

from src.preprocessing import preprocess_image
from src.document_detection import (
    order_points,
    detect_hough_lines,
    draw_document_corners
)
from src.perspective import (
    calculate_dimensions,
    correct_perspective,
    enhance_document
)


@pytest.fixture
def sample_image():
    """Create a synthetic document image."""
    image = np.zeros((600, 800, 3), dtype=np.uint8)

    document = np.array([
        [150, 100],
        [650, 120],
        [700, 500],
        [100, 480]
    ], dtype=np.int32)

    cv2.fillConvexPoly(
        image, document, (255, 255, 255)
    )

    return image


@pytest.fixture
def sample_corners():
    return np.array([
        [150, 100],
        [650, 120],
        [700, 500],
        [100, 480]
    ], dtype=np.float32)


def test_preprocessing(sample_image):
    results = preprocess_image(sample_image)

    assert "grayscale" in results
    assert "blurred" in results
    assert "edges" in results

    assert results["grayscale"].ndim == 2
    assert results["blurred"].shape == (600, 800)
    assert results["edges"].dtype == np.uint8


def test_preprocessing_empty_image():
    with pytest.raises(ValueError):
        preprocess_image(None)


def test_order_points(sample_corners):
    shuffled = sample_corners[[2, 0, 3, 1]]

    ordered = order_points(shuffled)

    assert ordered.shape == (4, 2)

    np.testing.assert_array_equal(
        ordered[0], [150, 100]
    )

    np.testing.assert_array_equal(
        ordered[2], [700, 500]
    )


def test_hough_lines(sample_image):
    processed = preprocess_image(sample_image)

    result, count = detect_hough_lines(
        processed["edges"], sample_image
    )

    assert result.shape == sample_image.shape
    assert isinstance(count, int)
    assert count >= 0


def test_calculate_dimensions(sample_corners):
    width, height = calculate_dimensions(
        sample_corners
    )

    assert width > 0
    assert height > 0


def test_perspective_correction(
    sample_image, sample_corners
):
    corrected, matrix = correct_perspective(
        sample_image, sample_corners
    )

    assert corrected is not None
    assert corrected.size > 0
    assert matrix.shape == (3, 3)
    assert np.isfinite(matrix).all()

    width, height = calculate_dimensions(
        sample_corners
    )

    assert corrected.shape[1] == width
    assert corrected.shape[0] == height


def test_perspective_corner_mapping(
    sample_image, sample_corners
):
    corrected, matrix = correct_perspective(
        sample_image, sample_corners
    )

    transformed = cv2.perspectiveTransform(
        sample_corners.reshape(1, 4, 2),
        matrix
    ).reshape(4, 2)

    height, width = corrected.shape[:2]

    expected = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    np.testing.assert_allclose(
        transformed,
        expected,
        atol=1e-2
    )


def test_invalid_perspective(sample_corners):
    with pytest.raises(ValueError):
        correct_perspective(None, sample_corners)


def test_invalid_corners(sample_image):
    corners = np.array([
        [0, 0],
        [np.nan, 0],
        [100, 100],
        [0, 100]
    ])

    with pytest.raises(ValueError):
        correct_perspective(sample_image, corners)


def test_enhancement(sample_image):
    result = enhance_document(sample_image)

    assert result.ndim == 2
    assert result.dtype == np.uint8

    unique_values = np.unique(result)

    assert np.isin(
        unique_values, [0, 255]
    ).all()


def test_draw_corners(
    sample_image, sample_corners
):
    result = draw_document_corners(
        sample_image, sample_corners
    )

    assert result.shape == sample_image.shape
    assert np.any(result != sample_image)
