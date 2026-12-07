"""Central agent orchestration API."""

from fastapi import APIRouter

from backend.app.core.config import Settings
from backend.app.schemas.agent import AgentRequest, AgentResponse
from backend.app.services.agent import run_agent
from backend.app.services.rag import LocalRAGStore


def create_agent_router(
    config: Settings,
    rag_store: LocalRAGStore,
) -> APIRouter:
    router = APIRouter(prefix="/agent", tags=["agent"])

    @router.post("/run", response_model=AgentResponse)
    async def run(request: AgentRequest) -> AgentResponse:
        return await run_agent(
            config,
            request.request,
            request.tools,
            rag_store,
        )

    return router
