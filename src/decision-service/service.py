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
        self.config = get_config().decision_service()
        self.weights = self.config.weights
        self.threshold = self.config.rejection_threshold

    def calculate_morph_score(
        self,
        tamper_result: any,
        ocr_result: any,
        layout_result: any,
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
        
        morph_score = (
            self.weights["tamper_model"] * tamper_model_score +
            self.weights["texture_anomaly"] * texture_anomaly_score +
            self.weights["ocr_alignment_error"] * ocr_alignment_error_score +
            self.weights["logo_mismatch"] * logo_mismatch_score +
            self.weights["watermark_mismatch"] * watermark_mismatch_score
        )
        
        return MorphScoreResult(
            morph_score=morph_score,
            tamper_model_score=tamper_model_score,
            texture_anomaly_score=texture_anomaly_score,
            ocr_alignment_error_score=ocr_alignment_error_score,
            logo_mismatch_score=logo_mismatch_score,
            watermark_mismatch_score=watermark_mismatch_score,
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
