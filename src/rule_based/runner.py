"""
Rule-Based Runner
Executes the fixed, deterministic pipeline
"""
from src.common.core.logging import get_logger
from src.common.core.pipeline import PipelineOrchestrator

logger = get_logger(__name__)

class RuleBasedRunner:
    def __init__(self):
        self.orchestrator = PipelineOrchestrator()
        logger.info("rule_based_runner_initialized")

    async def process(self, document_id: str, image_path: str, **kwargs):
        return await self.orchestrator.process_document(document_id, image_path)

    async def generate_forensic_report(self, image_path: str, document_type: str = "unknown"):
        return await self.orchestrator.generate_forensic_report(image_path, document_type)

rule_based_runner = RuleBasedRunner()
