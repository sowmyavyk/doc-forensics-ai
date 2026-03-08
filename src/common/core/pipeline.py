import time
from pathlib import Path

from src.common.core.config import get_config
from src.common.core.logging import get_logger
from src.common.models.document import (
    DocumentAnalysisResult,
    DocumentStatus,
    DocumentType,
    LayoutResult,
    MorphScoreResult,
    TamperResult,
    ValidationResult,
)

logger = get_logger(__name__)


class PipelineOrchestrator:
    def __init__(self):
        self.config = get_config()
        
        from src.document_service.service import DocumentService
        from src.scanner_service.service import ScannerService
        from src.layout_service.service import LayoutService
        from src.tamper_service.service import TamperService
        from src.knowledge_service.service import KnowledgeService
        from src.decision_service.service import DecisionService
        
        self.document_service = DocumentService()
        self.scanner_service = ScannerService()
        self.layout_service = LayoutService()
        self.tamper_service = TamperService()
        self.knowledge_service = KnowledgeService()
        self.decision_service = DecisionService()

    async def process_document(self, document_id: str, image_path: str) -> DocumentAnalysisResult:
        start_time = time.time()
        
        logger.info("pipeline_started", document_id=document_id, image_path=image_path)
        
        normalized_path = image_path.rsplit(".", 1)[0] + "_normalized.jpg"
        
        try:
            normalized = await self.scanner_service.process_document(image_path, normalized_path)
            logger.info("scanning_complete", document_id=document_id)
            
            layout_result: LayoutResult = await self.layout_service.process_layout(normalized_path)
            logger.info("layout_complete", document_id=document_id, doc_type=layout_result.document_type)
            
            tamper_result: TamperResult = await self.tamper_service.detect_tampering(normalized_path)
            logger.info("tamper_detection_complete", document_id=document_id)
            
            validation_result: ValidationResult = (
                self.knowledge_service.validate_document_structure(
                    layout_result.document_type,
                    layout_result,
                )
            )
            logger.info("validation_complete", document_id=document_id, score=validation_result.validation_score)
            
            morph_score: MorphScoreResult = self.decision_service.calculate_morph_score(
                tamper_result,
                None,
                layout_result,
            )
            
            decision = self.decision_service.make_decision(morph_score, validation_result)
            
            processing_time_ms = int((time.time() - start_time) * 1000)
            
            result = DocumentAnalysisResult(
                document_id=document_id,
                status=decision.status,
                document_type=layout_result.document_type,
                morph_score=morph_score,
                validation=validation_result,
                tamper_result=tamper_result,
                layout_result=layout_result,
                detected_issues=decision.detected_issues,
                processing_time_ms=processing_time_ms,
            )
            
            logger.info(
                "pipeline_complete",
                document_id=document_id,
                status=result.status,
                processing_time_ms=processing_time_ms,
            )
            
            return result
            
        except Exception as e:
            logger.error("pipeline_failed", document_id=document_id, error=str(e))
            
            processing_time_ms = int((time.time() - start_time) * 1000)
            
            return DocumentAnalysisResult(
                document_id=document_id,
                status=DocumentStatus.ERROR,
                document_type=DocumentType.UNKNOWN,
                detected_issues=[f"Processing error: {str(e)}"],
                processing_time_ms=processing_time_ms,
            )
