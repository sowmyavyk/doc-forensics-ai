"""
Pipeline Orchestrator - Complete Document Forgery Detection Pipeline

Now outputs detailed FORENSIC REPORTS instead of just scores!
"""

import time
from pathlib import Path
from typing import Optional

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
    """
    Complete pipeline orchestrator with forensic report output
    """
    
    def __init__(self):
        self.config = get_config()
        
        # Import all services
        from src.rule_based.services.document_service.service import DocumentService
        from src.rule_based.services.scanner_service.service import ScannerService
        from src.rule_based.services.layout_service.service import LayoutService
        from src.rule_based.services.tamper_service.service import TamperDetectionService
        from src.rule_based.services.ocr_service.service import OCRService
        from src.rule_based.services.signature_service.service import SignatureVerificationService
        from src.rule_based.services.forensic_service.service import ForensicReportService
        from src.rule_based.services.template_service.service import TemplateAnalyzer, TemplateTrainer
        
        # Initialize services
        self.document_service = DocumentService()
        self.scanner_service = ScannerService()
        self.layout_service = LayoutService()
        self.tamper_service = TamperDetectionService()
        self.ocr_service = OCRService()
        self.signature_service = SignatureVerificationService()
        self.forensic_service = ForensicReportService()
        self.template_analyzer = TemplateAnalyzer(TemplateTrainer())
        
        # Load templates from disk if available
        try:
            self.template_analyzer.trainer.load_templates()
            logger.info("templates_loaded", count=len(self.template_analyzer.trainer.templates))
        except Exception as e:
            logger.warning("templates_load_failed", error=str(e))
        
        logger.info("pipeline_orchestrator_initialized")
    
    async def process_document(
        self, 
        document_id: str, 
        image_path: str,
    ) -> DocumentAnalysisResult:
        """Process document and return forensic report"""
        
        start_time = time.time()
        
        logger.info("pipeline_started", document_id=document_id, image_path=image_path)
        
        normalized_path = image_path.rsplit(".", 1)[0] + "_normalized.jpg"
        
        try:
            # Step 1: Scanner
            normalized = await self.scanner_service.process_document(image_path, normalized_path)
            logger.info("scanning_complete", document_id=document_id)
            
            # Step 2: Layout Analysis
            layout_result: LayoutResult = await self.layout_service.process_layout(normalized_path)
            doc_type = layout_result.document_type
            logger.info("layout_complete", document_id=document_id, doc_type=doc_type)
            
            # Step 3: OCR
            ocr_result = await self.ocr_service.process_ocr(
                normalized_path, 
                doc_type.value if doc_type != DocumentType.UNKNOWN else "pan_card"
            )
            logger.info("ocr_complete", document_id=document_id, words=len(ocr_result.words))
            
            # Step 4: Tamper Detection (optional, still useful for evidence)
            tamper_result: TamperResult = await self.tamper_service.detect_tampering(normalized_path)
            logger.info("tamper_detection_complete", document_id=document_id)
            
            # Step 5: Generate FORENSIC REPORT (the main output!)
            forensic_report = await self.forensic_service.generate_report(
                image_path=normalized_path,
                document_type=doc_type.value if doc_type != DocumentType.UNKNOWN else "unknown",
                ocr_result=ocr_result,
                layout_result=layout_result,
                template_features=None  # Could add template features here
            )
            
            processing_time_ms = int((time.time() - start_time) * 1000)
            
            # Convert forensic report to DocumentAnalysisResult
            status = DocumentStatus.APPROVED
            if forensic_report.decision == "REJECTED":
                status = DocumentStatus.REJECTED
            elif forensic_report.decision == "NEEDS_REVIEW":
                status = DocumentStatus.REJECTED  # Treat as rejected for now
            
            # Build issues list from anomalies
            detected_issues = [
                f"[{a.severity.value}] {a.description}"
                for a in forensic_report.anomalies
            ]
            
            result = DocumentAnalysisResult(
                document_id=document_id,
                status=status,
                document_type=doc_type,
                morph_score=MorphScoreResult(
                    morph_score=1 - forensic_report.overall_confidence,
                    tamper_model_score=tamper_result.tamper_confidence if tamper_result else 0,
                    texture_anomaly_score=tamper_result.texture_anomaly_score if tamper_result else 0,
                    ocr_alignment_error_score=ocr_result.alignment_error_score if ocr_result else 0,
                    logo_mismatch_score=0,
                    watermark_mismatch_score=0,
                ),
                validation=ValidationResult(
                    document_type=doc_type,
                    expected_layout={},
                    mismatches=detected_issues,
                    validation_score=forensic_report.overall_confidence,
                ),
                tamper_result=tamper_result,
                ocr_result=ocr_result,
                layout_result=layout_result,
                detected_issues=detected_issues,
                processing_time_ms=processing_time_ms,
            )
            
            logger.info(
                "pipeline_complete",
                document_id=document_id,
                decision=forensic_report.decision,
                anomalies=len(forensic_report.anomalies),
                processing_time_ms=processing_time_ms,
            )
            
            # Store forensic report in result for access
            result.forensic_report = forensic_report
            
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
    
    async def generate_forensic_report(
        self,
        image_path: str,
        document_type: str = "unknown",
    ) -> dict:
        """Generate just the forensic report (for API)"""
        
        # Run necessary preprocessing
        normalized_path = image_path.rsplit(".", 1)[0] + "_normalized.jpg"
        
        await self.scanner_service.process_document(image_path, normalized_path)
        
        layout_result = await self.layout_service.process_layout(normalized_path)
        
        ocr_result = await self.ocr_service.process_ocr(
            normalized_path,
            document_type
        )
        
        # Get template features if available
        template_features_dict = None
        template_info = None
        
        # Try to get template features from trained templates
        try:
            template = self.template_analyzer.trainer.templates.get(document_type)
            if template:
                # Convert TemplateFeatures to dict for forensic service
                tf = template.features
                template_features_dict = {
                    "document_type": tf.document_type,
                    "text_regions": tf.text_regions,
                    "logo_position": tf.logo_position,
                    "watermark_position": tf.watermark_position,
                    "color_histogram": tf.color_histogram.tolist() if hasattr(tf.color_histogram, 'tolist') else tf.color_histogram,
                    "edge_density": float(tf.edge_density),
                    "structure_hierarchy": tf.structure_hierarchy,
                    "image_size": tf.image_size,
                    "has_logo": tf.logo_position is not None,
                    "has_watermark": tf.watermark_position is not None,
                    "template_samples": template.sample_count,
                }
                template_info = {
                    "document_type": template.document_type,
                    "sample_count": template.sample_count,
                    "trained": True,
                }
                logger.info("template_features_loaded", document_type=document_type, samples=template.sample_count)
            else:
                logger.info("no_template_found", document_type=document_type)
        except Exception as e:
            logger.warning("template_features_error", error=str(e))
        
        # Generate forensic report WITH template features for comparison
        report = await self.forensic_service.generate_report(
            image_path=normalized_path,
            document_type=document_type,
            ocr_result=ocr_result,
            layout_result=layout_result,
            template_features=template_features_dict,
        )
        
        # Get OCR text for cognitive reasoning
        ocr_text = ""
        template_ocr_text = None
        if ocr_result and hasattr(ocr_result, 'text'):
            ocr_text = ocr_result.text
        
        # Get template OCR text if available
        if template_features_dict:
            # Try to get stored OCR text from template
            try:
                template_obj = self.template_analyzer.trainer.templates.get(document_type)
                if template_obj and hasattr(template_obj, 'features_list') and template_obj.features_list:
                    # Could store OCR text during training
                    pass
            except:
                pass
        
        # Perform cognitive reasoning
        cognitive_result = await self.forensic_service.cognitive_reasoner.analyze(
            image_path=normalized_path,
            ocr_text=ocr_text,
            template_ocr_text=template_ocr_text,
            anomalies=report.anomalies
        )
        
        # If cognitive reasoning says needs review, update decision
        if cognitive_result.get("needs_review") and report.decision == "APPROVED":
            # Downgrade to NEEDS_REVIEW if cognitive reasoning found issues
            report.decision = "NEEDS_REVIEW"
            report.summary = f"Document needs manual verification. {cognitive_result.get('explanation', '')}"
        
        return {
            "decision": report.decision,
            "summary": report.summary,
            "confidence": report.overall_confidence,
            "document_type": report.document_type,
            "anomalies": [
                {
                    "type": a.type.value,
                    "description": a.description,
                    "severity": a.severity.value,
                    "confidence": a.confidence,
                    "location": a.location.to_dict() if a.location else None,
                    "evidence": a.evidence,
                }
                for a in report.anomalies
            ],
            "analysis_details": report.analysis_details,
            "template_info": template_info,
            "cognitive_analysis": {
                "logical_consistency": cognitive_result.get("logical_consistency", []),
                "perceptual_anomalies": cognitive_result.get("perceptual_anomalies", []),
                "explanation": cognitive_result.get("explanation", ""),
                "confidence": cognitive_result.get("confidence", 0.5),
            },
        }
