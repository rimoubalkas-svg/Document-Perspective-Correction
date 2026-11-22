
from pathlib import Path

import cv2
import numpy as np


def load_image(image_path):
    """Load an image and check that it is valid."""
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    return image


def preprocess_image(image, canny_low=50, canny_high=150):
    """
    Apply grayscale, Gaussian smoothing and Canny detection.

    Returns a dictionary with all intermediate images.
    """
    if image is None or image.size == 0:
        raise ValueError("The input image is empty.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        sigmaX=0
    )

    edges = cv2.Canny(
        blurred,
        threshold1=canny_low,
        threshold2=canny_high
    )

    return {
        "original": image,
        "grayscale": gray,
        "blurred": blurred,
        "edges": edges
    }


def save_preprocessing_results(results, output_dir):
    """Save each preprocessing stage."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, image in results.items():
        output_path = output_dir / f"{name}.png"

        success = cv2.imwrite(
            str(output_path),
            image
        )

        if not success:
            raise IOError(
                f"Failed to save: {output_path}"
            )

        print(f"Saved: {output_path}")


if __name__ == "__main__":
    input_path = Path("data/raw/document.jpg")
    output_dir = Path("data/processed")

    print("=== PROJECT 11: PREPROCESSING ===")

    image = load_image(input_path)

    results = preprocess_image(image)

    save_preprocessing_results(
        results,
        output_dir
    )

    print("\nPreprocessing completed successfully!")
