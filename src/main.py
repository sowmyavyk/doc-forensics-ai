from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.common.core.config import get_config
from src.common.core.logging import get_logger, setup_logging
from src.common.core.pipeline import PipelineOrchestrator
from src.common.models.document import DocumentAnalysisResult

setup_logging()
logger = get_logger(__name__)

pipeline: Optional[PipelineOrchestrator] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    logger.info("application_starting")
    pipeline = PipelineOrchestrator()
    yield
    logger.info("application_shutdown")


app = FastAPI(
    title="DocCheck API",
    description="Document tampering detection system with ML + RAG",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    document_id: str


class AnalyzeResponse(BaseModel):
    document_id: str
    status: str
    document_type: str
    morph_score: float
    detected_issues: list[str]
    processing_time_ms: int


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "doccheck"}


@app.get("/")
async def index():
    return FileResponse(Path(__file__).parent.parent / "index.html")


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
async def analyze_document(document_id: str):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    image_path = pipeline.document_service.get_document_path(document_id)
    if not image_path:
        raise HTTPException(status_code=404, detail="Document not found")
    
    result = await pipeline.process_document(document_id, image_path)
    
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
