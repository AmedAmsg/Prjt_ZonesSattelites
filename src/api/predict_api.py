import threading
from contextlib import asynccontextmanager

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from src.models.config import (CLASS_NAMES, CONF_THRESHOLD, IMAGE_SIZE, MAX_BATCH_SIZE,
                    MAX_IMAGE_BYTES, MODEL_PATH, MODEL_VERSION, NUM_CLASSES)
from src.predictor.predictor import Predictor
from src.api.schemas import BatchResponse, ClassScore, HealthResponse, PredictionResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    
    app.state.predictor = Predictor(MODEL_PATH)
    app.state.lock = threading.Lock()
    # Warm-up : la première inférence est lente (construction du graphe)
    app.state.predictor.predict_proba([np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)])
    yield


app = FastAPI(title="Landcover Classification API", version=MODEL_VERSION, lifespan=lifespan)


async def read_image(file: UploadFile) -> tf.Tensor:
    data = await file.read(MAX_IMAGE_BYTES + 1)
    if not data:
        raise HTTPException(400, f"Fichier vide : {file.filename}")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"Image trop lourde (max {MAX_IMAGE_BYTES // 1_000_000} Mo)")
    try:
        # Même décodeur TensorFlow qu'à l'entraînement
        return tf.io.decode_image(data, channels=3, expand_animations=False)
    except tf.errors.InvalidArgumentError:
        raise HTTPException(415, "Format non supporté (utilise JPEG, PNG, BMP ou GIF)")


def run_inference(request: Request, images):
    # Verrou : un seul appel au modèle à la fois (le predict est bloquant)
    with request.app.state.lock:
        return request.app.state.predictor.predict_proba(images)


def to_response(probs, filename, top_k) -> PredictionResponse:
    order = np.argsort(probs)[::-1]
    best = int(order[0])
    return PredictionResponse(
        filename=filename,
        label=CLASS_NAMES[best],
        confidence=float(probs[best]),
        is_uncertain=bool(probs[best] < CONF_THRESHOLD),
        top_k=[ClassScore(label=CLASS_NAMES[i], probability=float(probs[i])) for i in order[:top_k]],
        probabilities={CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)},
    )


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_version=MODEL_VERSION, classes=CLASS_NAMES)


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile = File(...),
                  top_k: int = Query(3, ge=1, le=NUM_CLASSES)):
    image = await read_image(file)
    probs = await run_in_threadpool(run_inference, request, [image])
    return to_response(probs[0], file.filename, top_k)


@app.post("/predict-batch", response_model=BatchResponse)
async def predict_batch(request: Request, files: list[UploadFile] = File(...),
                        top_k: int = Query(3, ge=1, le=NUM_CLASSES)):
    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(413, f"Maximum {MAX_BATCH_SIZE} images par requête")
    images = [await read_image(f) for f in files]
    probs = await run_in_threadpool(run_inference, request, images)   # un seul lot
    preds = [to_response(p, f.filename, top_k) for p, f in zip(probs, files)]
    return BatchResponse(count=len(preds), predictions=preds)

