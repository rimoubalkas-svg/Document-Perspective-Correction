from time import perf_counter
from typing import Literal

import cv2
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from src.features import InvalidImage, LIMIT, NAMES, decode
from src.quality_model import LABELS, evaluate, load
from src.services import scan

app = FastAPI(title="SmartDoc AI")
UPLOAD = {"requestBody": {"required": True, "content": {
    mime: {"schema": {"type": "string", "format": "binary"}}
    for mime in ("image/jpeg", "image/png")}}}


async def photo(request: Request):
    mime = request.headers.get("content-type", "").split(";")[0].lower()
    if mime not in UPLOAD["requestBody"]["content"]:
        raise HTTPException(415, "JPEG ou PNG requis.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > LIMIT:
            raise HTTPException(413, "Fichier supérieur à 10 Mio.")
        data.extend(chunk)
    try:
        return await run_in_threadpool(decode, data, mime)
    except InvalidImage as error:
        raise HTTPException(error.status, str(error)) from error


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def info():
    bundle = load()
    meta = bundle.get("metadata", {}) if bundle else {}
    return dict(trained=bool(bundle), features=NAMES, classes=LABELS,
                dataset=meta.get("dataset"), task=meta.get("task"), positive=meta.get("positive"))


@app.post("/predict-quality", openapi_extra=UPLOAD)
def quality(image=Depends(photo)):
    return evaluate(image)


@app.post("/scan", openapi_extra=UPLOAD, response_class=Response,
          responses={200: {"content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}}})
def correct(image=Depends(photo), page: Literal["a4_portrait", "auto"] = "a4_portrait",
            mode: Literal["gray", "bw", "color"] = "gray"):
    modes = {"gray": "Niveaux de gris", "bw": "Noir et blanc", "color": "Couleurs d’origine"}
    start = perf_counter()
    try:
        result = scan(image, page, modes[mode], 50, 150)
    except (ValueError, cv2.error, RuntimeError) as error:
        raise HTTPException(422, "Correction impossible. Cadrez les quatre coins.") from error
    return Response(result["downloads"][1], media_type="image/png", headers={
        "X-Processing-Ms": f"{1000 * (perf_counter() - start):.2f}",
        "X-Corners-Uncertain": str(result["uncertain"]).lower()})
