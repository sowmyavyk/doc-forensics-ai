from src.common.core.config import get_config
from src.common.core.logging import get_logger
from src.common.models.document import (
    DecisionRequest,
    DecisionResponse,
    DocumentStatus,
    MorphScoreResult,
    ValidationResult,
)

logger = get_logger(__name__)


class DecisionService:
    def __init__(self):
        self.config = get_config().decision_service
        self.weights = self.config.weights
        self.threshold = self.config.rejection_threshold

    def calculate_morph_score(
        self,
        tamper_result: any,
        ocr_result: any,
        layout_result: any,
        structure_result: any = None,
    ) -> MorphScoreResult:
        tamper_model_score = tamper_result.tamper_confidence if tamper_result else 0.0
        
        texture_anomaly_score = (
            tamper_result.texture_anomaly_score if tamper_result else 0.0
        )
        
        ocr_alignment_error_score = (
            ocr_result.alignment_error_score if ocr_result else 0.0
        )
        
        logo_mismatch_score = 0.0
        if layout_result and not layout_result.logo_regions:
            logo_mismatch_score = 0.5
        
        watermark_mismatch_score = 0.0
        
        structure_anomaly_score = 0.0
        template_confidence_score = 0.0
        if structure_result:
            structure_anomaly_score = structure_result.anomaly_score
            template_confidence_score = 1.0 - structure_result.template_confidence
        
        weights = self.weights
        morph_score = (
            weights.get("tamper_model", 0.35) * tamper_model_score +
            weights.get("texture_anomaly", 0.25) * texture_anomaly_score +
            weights.get("ocr_alignment_error", 0.15) * ocr_alignment_error_score +
            weights.get("logo_mismatch", 0.10) * logo_mismatch_score +
            weights.get("watermark_mismatch", 0.05) * watermark_mismatch_score +
            weights.get("structure_anomaly", 0.20) * structure_anomaly_score +
            weights.get("template_mismatch", 0.10) * template_confidence_score
        )
        
        return MorphScoreResult(
            morph_score=morph_score,
            tamper_model_score=tamper_model_score,
            texture_anomaly_score=texture_anomaly_score,
            ocr_alignment_error_score=ocr_alignment_error_score,
            logo_mismatch_score=logo_mismatch_score,
            watermark_mismatch_score=watermark_mismatch_score,
            structure_anomaly_score=structure_anomaly_score,
            template_confidence_score=template_confidence_score,
        )

    def make_decision(
        self,
        morph_score: MorphScoreResult,
        validation_result: ValidationResult,
    ) -> DecisionResponse:
        issues = []
        
        if morph_score.tamper_model_score > 0.5:
            issues.append("High tampering confidence detected")
        
        if morph_score.texture_anomaly_score > 0.6:
            issues.append("Texture anomalies detected (possible paint overlay)")
        
        if morph_score.ocr_alignment_error_score > 0.5:
            issues.append("Text alignment anomalies detected")
        
        if morph_score.logo_mismatch_score > 0.3:
            issues.append("Logo mismatch or missing")
        
        if morph_score.watermark_mismatch_score > 0.3:
            issues.append("Watermark mismatch or missing")
        
        if hasattr(morph_score, 'structure_anomaly_score'):
            if morph_score.structure_anomaly_score > 0.4:
                issues.append("Document structure anomaly detected (Bayesian analysis)")
        
        if hasattr(morph_score, 'template_confidence_score'):
            if morph_score.template_confidence_score > 0.5:
                issues.append("Template mismatch detected via recursive model")
        
        if validation_result.mismatches:
            issues.extend(validation_result.mismatches)
        
        should_reject = (
            morph_score.morph_score > self.threshold or
            validation_result.validation_score < 0.4
        )
        
        status = DocumentStatus.REJECTED if should_reject else DocumentStatus.APPROVED
        
        reason = "Document appears authentic" if status == DocumentStatus.APPROVED else "Document failed validation checks"
        
        logger.info(
            "decision_made",
            status=status,
            morph_score=morph_score.morph_score,
            threshold=self.threshold,
            validation_score=validation_result.validation_score,
            issues_count=len(issues),
        )
        
        return DecisionResponse(
            document_id="",
            status=status,
            morph_score=morph_score.morph_score,
            reason=reason,
            detected_issues=issues,
        )
