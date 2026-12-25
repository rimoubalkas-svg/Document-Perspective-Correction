from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps

LIMIT = 10 * 1024**2
NAMES = ["sharpness", "brightness", "contrast", "dark", "bright"]


class InvalidImage(ValueError):
    def __init__(self, message, status=422):
        super().__init__(message)
        self.status = status


def decode(data, mime=None):
    if not data:
        raise InvalidImage("Fichier vide.")
    if len(data) > LIMIT:
        raise InvalidImage("Fichier supérieur à 10 Mio.", 413)
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as photo:
            if mime is not None and mime != Image.MIME[photo.format]:
                raise InvalidImage("Type MIME incorrect.", 415)
            if min(photo.size) < 32 or max(photo.size) > 6000 or photo.width * photo.height > 16_000_000:
                raise InvalidImage("Dimensions hors limites.", 413)
            photo.verify()
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as photo:
            return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(photo).convert("RGB")), cv2.COLOR_RGB2BGR)
    except InvalidImage:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError, cv2.error) as exc:
        raise InvalidImage("Image JPEG ou PNG illisible.") from exc


def measure(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return dict(zip(NAMES, map(float, (
        cv2.Laplacian(gray, cv2.CV_64F).var(), gray.mean(), gray.std(),
        (gray < 20).mean(), (gray > 245).mean(),
    ))))
