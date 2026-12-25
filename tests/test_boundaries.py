import cv2
import numpy as np
import pytest

from src.document_detection import detect_document, order_points
from src.preprocessing import preprocess_image
from src.services import scan
from scripts.evaluate_cv import iou


def test_diamond_order_is_stable():
    diamond = np.float32([[80, 0], [160, 80], [80, 160], [0, 80]])
    for shift in range(4):
        np.testing.assert_array_equal(order_points(np.roll(diamond[::-1], shift, axis=0)), diamond)


@pytest.mark.parametrize("point", [[0, 0], [2, 2], [np.nan, 5]])
def test_invalid_hull(point):
    with pytest.raises(ValueError):
        order_points([[0, 0], [10, 0], [0, 10], point])


def test_small_input():
    with pytest.raises(ValueError):
        detect_document(np.zeros((12, 20, 3), np.uint8), np.zeros((12, 20), np.uint8))


def test_page_over_text_and_frame():
    img = np.full((480, 720, 3), 120, np.uint8)
    expected = np.int32([[175, 45], [490, 65], [525, 425], [155, 405]])
    cv2.fillConvexPoly(img, expected, (235, 235, 235))
    cv2.rectangle(img, (220, 110), (455, 340), (0, 0, 0), 4)
    actual, _, _ = detect_document(img, preprocess_image(img)["edges"])
    assert iou(actual, expected) > .9


def test_uncertain_small_target():
    img = np.zeros((500, 700, 3), np.uint8)
    cv2.rectangle(img, (275, 190), (425, 310), (255, 255, 255), -1)
    result = scan(img, "auto", "Noir et blanc", 50, 150)
    assert result["uncertain"]
    assert set(np.unique(result["final"])) <= {0, 255}
    color = scan(img, "auto", "Couleurs d’origine", 50, 150)
    np.testing.assert_array_equal(color["corrected"], color["final"])
