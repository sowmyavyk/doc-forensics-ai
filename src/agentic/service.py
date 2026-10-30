"""
Agentic Service (Legacy + Future LangGraph)
Thin entrypoint for agentic path. Will be replaced/extended with LangGraph StateGraph.
"""
from src.common.core.logging import get_logger
from src.agentic.services.agent_service.service import AgenticForgeryDetectionSystem

logger = get_logger(__name__)

class AgenticService:
    def __init__(self):
        self.agent_system = AgenticForgeryDetectionSystem()
        logger.info("agentic_service_initialized_legacy")

    async def process_document(self, document_path: str, services: dict, template_id=None, document_type=None):
        return await self.agent_system.process_document(
            document_path=document_path,
            services=services,
            template_id=template_id,
            document_type=document_type,
        )

    async def get_learning(self):
        return await self.agent_system.learner.get_improvements()

agentic_service = AgenticService()
