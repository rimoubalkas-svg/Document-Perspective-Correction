
# Project 11 — Document Perspective Correction

## 1. Project Overview

This project implements automatic document perspective correction
using Python and OpenCV.

The objective is to transform a photograph of a document taken
at an angle into a flat, rectangular, readable scanned image.

## 2. Technologies

- Python 3.11
- OpenCV
- NumPy
- Streamlit
- Scikit-image
- Pillow
- Pytest

## 3. Processing Pipeline

### Phase 1: Preprocessing
- Convert the image to grayscale.
- Apply Gaussian smoothing.
- Detect edges using Canny.

### Phase 2: Feature Extraction
- Detect straight lines using HoughLinesP.
- Identify document contours.
- Extract the four document corners.
- Use enhanced thresholding as a fallback.

### Phase 3: Perspective Transformation
- Calculate the transformation matrix.
- Apply getPerspectiveTransform().
- Apply warpPerspective().

### Phase 4: Final Correction
- Generate a corrected color document.
- Generate an enhanced black-and-white scan.
- Allow image downloads through Streamlit.

## 4. Project Structure

Document-Perspective-Correction/
    app.py
    requirements.txt
    README.md
    src/
        preprocessing.py
        document_detection.py
        perspective.py
        pipeline.py
    data/
        raw/
        processed/
    results/
    tests/
        test_pipeline.py

## 5. Installation

Create a virtual environment:

    py -3.11 -m venv .venv

Activate it:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

## 6. Execution

Preprocessing:

    python -m src.preprocessing

Document detection:

    python -m src.document_detection

Perspective correction:

    python -m src.perspective

Streamlit application:

    streamlit run app.py

## 7. Testing

Run:

    python -m pytest tests/ -v

Latest verified result:
11 tests passed, 0 failed.

## 8. Generated Results

- detected_corners.png
- corrected_document.png
- scanned_document.png
- transformation_matrix.csv
- test_results.txt

## 9. Limitations

Document detection depends on visible paper boundaries,
lighting conditions, and background contrast.

Perspective correction cannot restore document content
missing from the original photograph.

Automated unit tests validate processing functions and
geometric transformations. They do not establish accuracy
on a labeled real-world dataset.

## 10. Conclusion

The project demonstrates a complete classical computer
vision pipeline for document perspective correction.

It combines edge detection, feature extraction,
geometric transformation, and image enhancement.

A Streamlit interface makes the functionality accessible
through a web application.
