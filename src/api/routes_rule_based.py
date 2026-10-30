"""
Rule-Based API Routes - Fixed deterministic pipeline
"""
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.common.core.logging import get_logger
from src.rule_based import rule_based_runner

logger = get_logger(__name__)
router = APIRouter(prefix="", tags=["Rule-Based"])

class AnalyzeResponse(BaseModel):
    document_id: str
    status: str
    document_type: str
    morph_score: float
    detected_issues: list[str]
    processing_time_ms: int

@router.post("/upload", response_model=dict)
async def upload_document(file: UploadFile = File(...)):
    try:
        document_id, filepath = await rule_based_runner.orchestrator.document_service.upload_document(file)
        return {"document_id": document_id, "filepath": filepath, "message": "Document uploaded successfully"}
    except Exception as e:
        logger.error("upload_failed", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/analyze/{document_id}", response_model=AnalyzeResponse)
async def analyze_document(document_id: str, use_agentic: bool = False):
    image_path = rule_based_runner.orchestrator.document_service.get_document_path(document_id)
    if not image_path:
        raise HTTPException(status_code=404, detail="Document not found")
    result = await rule_based_runner.process(document_id, image_path)
    return AnalyzeResponse(
        document_id=result.document_id,
        status=result.status.value,
        document_type=result.document_type.value,
        morph_score=result.morph_score.morph_score if result.morph_score else 0.0,
        detected_issues=result.detected_issues,
        processing_time_ms=result.processing_time_ms,
    )

@router.get("/document/{document_id}")
async def get_document_status(document_id: str):
    image_path = rule_based_runner.orchestrator.document_service.get_document_path(document_id)
    if not image_path:
        raise HTTPException(status_code=404, detail="Document not found")
    result = await rule_based_runner.process(document_id, image_path)
    return result

@router.post("/forensic/analyze")
async def forensic_analyze(file: UploadFile = File(...), document_type: str = None):
    try:
        contents = await file.read()
        upload_dir = Path("./data/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)
        filename = f"forensic_{hash(contents)}.jpg"
        filepath = upload_dir / filename
        with open(filepath, "wb") as f:
            f.write(contents)
        report = await rule_based_runner.generate_forensic_report(str(filepath), document_type or "unknown")
        return report
    except Exception as e:
        logger.error("forensic_analyze_failed", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/template/train")
async def train_template(file: UploadFile = File(...), document_type: str = File(...)):
    try:
        contents = await file.read()
        upload_dir = Path("./data/templates")
        upload_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{document_type}_{hash(contents)}.jpg"
        filepath = upload_dir / filename
        with open(filepath, "wb") as f:
            f.write(contents)
        template = await rule_based_runner.orchestrator.template_analyzer.trainer.train_on_template(str(filepath), document_type)
        rule_based_runner.orchestrator.template_analyzer.trainer.save_templates()
        return {
            "status": "success",
            "message": f"Template trained for {document_type}",
            "document_type": document_type,
            "sample_count": template.sample_count,
            "templates_available": rule_based_runner.orchestrator.template_analyzer.trainer.get_trained_templates()
        }
    except Exception as e:
        logger.error("template_training_failed", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/template/analyze")
async def analyze_with_template(file: UploadFile = File(...), document_type: str = None):
    try:
        contents = await file.read()
        upload_dir = Path("./data/templates")
        upload_dir.mkdir(parents=True, exist_ok=True)
        filename = f"analyze_{hash(contents)}.jpg"
        filepath = upload_dir / filename
        with open(filepath, "wb") as f:
            f.write(contents)
        result = await rule_based_runner.orchestrator.template_analyzer.analyze(str(filepath), document_type)
        return result
    except Exception as e:
        logger.error("template_analysis_failed", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/template/list")
async def list_templates():
    return {"templates": rule_based_runner.orchestrator.template_analyzer.trainer.get_trained_templates()}
