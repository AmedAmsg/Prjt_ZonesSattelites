from pydantic import BaseModel


class ClassScore(BaseModel):
    label: str
    probability: float


class PredictionResponse(BaseModel):
    filename: str | None
    label: str
    confidence: float
    is_uncertain: bool | None
    top_k: list[ClassScore] | None
    probabilities: dict[str, float] | None


class BatchResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_version: str
    classes: list[str]