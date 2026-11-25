"""Supervised classification and model routing API."""

from fastapi import APIRouter

from backend.app.core.config import Settings
from backend.app.core.exceptions import ServiceUnavailableError
from backend.app.schemas.ml import ClassificationRequest, ClassificationResponse
from backend.app.services.model_router import route_model
from backend.app.services.task_classifier import TaskClassifier


def create_ml_router(config: Settings) -> APIRouter:
    router = APIRouter(prefix="/ml", tags=["supervised-ml"])
    classifier = TaskClassifier()

    @router.post("/classify", response_model=ClassificationResponse)
    async def classify(request: ClassificationRequest) -> ClassificationResponse:
        try:
            label = classifier.classify(request.text)
        except FileNotFoundError:
            raise ServiceUnavailableError(
                "The supervised task classifier has not been trained."
            ) from None
        return ClassificationResponse(
            label=label,
            model=route_model(label, config.ollama_model_name),
        )

    @router.get("/metrics")
    async def metrics() -> dict[str, object]:
        return classifier.metrics()

    return router
