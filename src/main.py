"""
DocCheck API - Document Forgery Detection System

Enhanced with:
- Transformer-based layout analysis (LayoutLMv3)
- DocForgeNet tamper detection
- Multi-modal fusion
- Agentic AI system
- GraphQL database layer
- Signature verification (YOLO + Siamese)
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.common.core.config import get_config
from src.common.core.logging import get_logger, setup_logging
from src.common.models.document import DocumentAnalysisResult
from src.api import rule_based_router, agentic_router
from src.rule_based import rule_based_runner

setup_logging()
logger = get_logger(__name__)

pipeline = rule_based_runner.orchestrator


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("application_starting")
    logger.info("application_started")
    yield
    logger.info("application_shutdown")


app = FastAPI(
    title="DocCheck API",
    description="State-of-the-art document forgery detection with AI agents",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(rule_based_router)
app.include_router(agentic_router)


class AnalyzeResponse(BaseModel):
    document_id: str
    status: str
    document_type: str
    morph_score: float
    detected_issues: list[str]
    processing_time_ms: int


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "doccheck", "version": "2.0.0"}


@app.get("/")
async def index():
    return FileResponse(Path(__file__).parent.parent / "index.html")


# ============== Document Upload & Analysis ==============

@app.post("/upload", response_model=dict)
async def upload_document(file: UploadFile = File(...)):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        document_id, filepath = await pipeline.document_service.upload_document(file)
        return {
            "document_id": document_id,
            "filepath": filepath,
            "message": "Document uploaded successfully",
        }
    except Exception as e:
        logger.error("upload_failed", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/analyze/{document_id}", response_model=AnalyzeResponse)
async def analyze_document(document_id: str, use_agentic: bool = False):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    image_path = pipeline.document_service.get_document_path(document_id)
    if not image_path:
        raise HTTPException(status_code=404, detail="Document not found")
    
    result = await pipeline.process_document(document_id, image_path, use_agentic)
    
    return AnalyzeResponse(
        document_id=result.document_id,
        status=result.status.value,
        document_type=result.document_type.value,
        morph_score=result.morph_score.morph_score if result.morph_score else 0.0,
        detected_issues=result.detected_issues,
        processing_time_ms=result.processing_time_ms,
    )


@app.get("/document/{document_id}", response_model=DocumentAnalysisResult)
async def get_document_status(document_id: str):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    image_path = pipeline.document_service.get_document_path(document_id)
    if not image_path:
        raise HTTPException(status_code=404, detail="Document not found")
    
    result = await pipeline.process_document(document_id, image_path)
    return result


@app.delete("/document/{document_id}")
async def delete_document(document_id: str):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    deleted = pipeline.document_service.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    
    return {"message": "Document deleted successfully"}


# ============== Template Management ==============

@app.post("/template/train")
async def train_template(
    file: UploadFile = File(...),
    document_type: str = File(...)
):
    """Upload template images to train the model"""
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        contents = await file.read()
        
        upload_dir = Path("./data/templates")
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"{document_type}_{hash(contents)}.jpg"
        filepath = upload_dir / filename
        
        with open(filepath, "wb") as f:
            f.write(contents)
        
        template = await pipeline.template_analyzer.trainer.train_on_template(
            str(filepath), 
            document_type
        )
        
        pipeline.template_analyzer.trainer.save_templates()
        
        return {
            "status": "success",
            "message": f"Template trained for {document_type}",
            "document_type": document_type,
            "sample_count": template.sample_count,
            "templates_available": pipeline.template_analyzer.trainer.get_trained_templates()
        }
        
    except Exception as e:
        logger.error("template_training_failed", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/template/analyze")
async def analyze_with_template(
    file: UploadFile = File(...),
    document_type: str = File(None)
):
    """Analyze document using trained templates"""
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        contents = await file.read()
        
        upload_dir = Path("./data/templates")
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"analyze_{hash(contents)}.jpg"
        filepath = upload_dir / filename
        
        with open(filepath, "wb") as f:
            f.write(contents)
        
        result = await pipeline.template_analyzer.analyze(str(filepath), document_type)
        
        return result
        
    except Exception as e:
        logger.error("template_analysis_failed", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/template/list")
async def list_templates():
    """List all trained templates"""
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return {
        "templates": pipeline.template_analyzer.trainer.get_trained_templates()
    }


# ============== Agentic AI Analysis ==============

@app.post("/agent/analyze")
async def agent_analyze(
    file: UploadFile = File(...),
    document_type: str = File(None)
):
    """Analyze document using agentic AI system"""
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        contents = await file.read()
        
        upload_dir = Path("./data/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"agent_{hash(contents)}.jpg"
        filepath = upload_dir / filename
        
        with open(filepath, "wb") as f:
            f.write(contents)
        
        services = {
            "tamper_service": pipeline.tamper_service,
            "signature_service": pipeline.signature_service,
            "fusion_service": pipeline.fusion_service,
        }
        
        result = await pipeline.agent_system.process_document(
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


@app.get("/agent/learning")
async def get_agent_learning():
    """Get agent learning patterns"""
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    improvements = await pipeline.agent_system.learner.get_improvements()
    
    return {"patterns": improvements}


# ============== GraphQL Database API ==============

from src.common.database_service.service import GraphQLService

graphql_db = GraphQLService()


@app.get("/db/templates")
async def db_list_templates(
    document_type: str = None,
    is_active: bool = True,
    limit: int = 20,
    offset: int = 0
):
    """List templates from database"""
    templates = graphql_db.list_templates(
        document_type=document_type,
        is_active=is_active,
        limit=limit,
        offset=offset,
    )
    return {"templates": [t.__dict__ for t in templates]}


@app.get("/db/analyses")
async def db_list_analyses(
    document_id: str = None,
    document_type: str = None,
    status: str = None,
    limit: int = 50,
    offset: int = 0
):
    """List analyses from database"""
    analyses = graphql_db.list_analyses(
        document_id=document_id,
        document_type=document_type,
        status=status,
        limit=limit,
        offset=offset,
    )
    return {"analyses": [a.__dict__ for a in analyses]}


@app.get("/db/stats")
async def db_get_stats():
    """Get system statistics"""
    return graphql_db.get_system_stats()


# ============== Individual Service Endpoints ==============

@app.post("/services/tamper")
async def detect_tamper(file: UploadFile = File(...)):
    """Detect tampering in document"""
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        contents = await file.read()
        
        upload_dir = Path("./data/temp")
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"tamper_{hash(contents)}.jpg"
        filepath = upload_dir / filename
        
        with open(filepath, "wb") as f:
            f.write(contents)
        
        result = await pipeline.tamper_service.detect_tampering(str(filepath))
        
        return {
            "tamper_confidence": result.tamper_confidence,
            "texture_anomaly_score": result.texture_anomaly_score,
            "tampered_regions": len(result.tampered_regions),
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/services/signature")
async def verify_signature(
    file: UploadFile = File(...),
    document_type: str = "unknown"
):
    """Verify signature in document"""
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        contents = await file.read()
        
        upload_dir = Path("./data/temp")
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"sig_{hash(contents)}.jpg"
        filepath = upload_dir / filename
        
        with open(filepath, "wb") as f:
            f.write(contents)
        
        result = await pipeline.signature_service.verify(str(filepath), document_type)
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/services/layout")
async def analyze_layout(file: UploadFile = File(...)):
    """Analyze document layout"""
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        contents = await file.read()
        
        upload_dir = Path("./data/temp")
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"layout_{hash(contents)}.jpg"
        filepath = upload_dir / filename
        
        with open(filepath, "wb") as f:
            f.write(contents)
        
        result = await pipeline.layout_service.process_layout(str(filepath))
        
        return {
            "document_type": result.document_type.value,
            "text_regions": len(result.text_regions),
            "logo_regions": len(result.logo_regions),
            "table_regions": len(result.table_regions),
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============== Forensic Report Endpoints ==============

@app.post("/forensic/analyze")
async def forensic_analysis(
    file: UploadFile = File(...),
    document_type: str = Form("unknown")
):
    """Generate detailed forensic report with anomaly explanations"""
    global pipeline
    
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        contents = await file.read()
        
        upload_dir = Path("./data/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"forensic_{hash(contents)}.jpg"
        filepath = upload_dir / filename
        
        with open(filepath, "wb") as f:
            f.write(contents)
        
        logger.info("forensic_request", document_type=document_type)
        
        report = await pipeline.generate_forensic_report(
            image_path=str(filepath),
            document_type=document_type,
        )
        
        return report
        
    except Exception as e:
        logger.error("forensic_analysis_failed", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))
