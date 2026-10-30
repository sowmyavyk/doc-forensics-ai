"""
Agentic API Routes - LangGraph based (new structure)
"""
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile

from src.common.core.logging import get_logger
from src.agentic import agentic_service

logger = get_logger(__name__)
router = APIRouter(prefix="/agent", tags=["Agentic"])

@router.post("/analyze")
async def agent_analyze(file: UploadFile = File(...), document_type: str = None):
    try:
        contents = await file.read()
        upload_dir = Path("./data/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)
        filename = f"agent_{hash(contents)}.jpg"
        filepath = upload_dir / filename
        with open(filepath, "wb") as f:
            f.write(contents)
        services = {
            "tamper_service": None,
            "signature_service": None,
            "fusion_service": None,
        }
        # Try to get from rule_based orchestrator if available
        try:
            from src.rule_based import rule_based_runner
            services = {
                "tamper_service": rule_based_runner.orchestrator.tamper_service,
                "signature_service": rule_based_runner.orchestrator.signature_service,
                "fusion_service": rule_based_runner.orchestrator.fusion_service,
            }
        except Exception as e:
            logger.warning("could_not_get_services", error=str(e))
        result = await agentic_service.process_document(
            document_path=str(filepath),
            services=services,
            document_type=document_type,
        )
        return {
            "workflow_id": result.workflow_id,
            "decision": result.decision,
            "confidence": result.confidence,
            "requires_human_review": result.requires_human_review,
            "report": result.report,
        }
    except Exception as e:
        logger.error("agent_analysis_failed", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/learning")
async def get_agent_learning():
    improvements = await agentic_service.get_learning()
    return {"patterns": improvements}
