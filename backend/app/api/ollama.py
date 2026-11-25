"""Local inference API routes."""

from fastapi import APIRouter

from backend.app.core.config import Settings
from backend.app.schemas.ollama import ChatRequest, ChatResponse, HealthResponse
from backend.app.services.model_router import route_model
from backend.app.services.ollama import check_ollama, generate_chat
from backend.app.services.task_classifier import TaskClassifier


def create_ollama_router(config: Settings) -> APIRouter:
    router = APIRouter(tags=["local-inference"])
    classifier = TaskClassifier()

    @router.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return await check_ollama(config)

    @router.post("/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest) -> ChatResponse:
        selected_model = request.model
        if selected_model is None:
            try:
                task_label = classifier.classify(request.prompt)
                selected_model = route_model(task_label, config.ollama_model_name)
            except FileNotFoundError:
                selected_model = config.ollama_model_name
        return await generate_chat(config, request.prompt, selected_model)

    return router
