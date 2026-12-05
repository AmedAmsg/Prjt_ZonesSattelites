import uvicorn
from src.models.config import (CLASS_NAMES, CONF_THRESHOLD, IMAGE_SIZE, MAX_BATCH_SIZE,
                               MAX_IMAGE_BYTES, MODEL_PATH, MODEL_VERSION, NUM_CLASSES)
from src.predictor.predictor import Predictor
from src.api.schemas import BatchResponse, ClassScore, HealthResponse, PredictionResponse

if __name__ == "__main__":
    uvicorn.run("src.api.predict_api:app", host="localhost", port=8000)