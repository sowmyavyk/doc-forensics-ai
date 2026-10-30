import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from src.common.models.document import (
    DocumentType,
    LayoutResult,
    TamperResult,
    MorphScoreResult,
    ValidationResult,
    BoundingBox,
    TextRegion,
)
from src.rule_based.services.decision_service.service import DecisionService


@pytest.fixture
def decision_service():
    with patch('src.decision_service.service.get_config') as mock_config:
        mock_config.return_value.decision_service = MagicMock(
            weights={
                "tamper_model": 0.35,
                "texture_anomaly": 0.25,
                "ocr_alignment_error": 0.20,
                "logo_mismatch": 0.10,
                "watermark_mismatch": 0.10,
            },
            rejection_threshold=0.6
        )
        service = DecisionService()
        service.weights = {
            "tamper_model": 0.35,
            "texture_anomaly": 0.25,
            "ocr_alignment_error": 0.20,
            "logo_mismatch": 0.10,
            "watermark_mismatch": 0.10,
        }
        service.threshold = 0.6
        return service


def test_calculate_morph_score_no_tampering(decision_service):
    tamper_result = TamperResult(
        tamper_confidence=0.1,
        tampered_regions=[],
        texture_anomaly_score=0.1,
    )
    
    ocr_result = MagicMock()
    ocr_result.alignment_error_score = 0.1
    
    layout_result = LayoutResult(
        text_regions=[TextRegion(bbox=BoundingBox(x=0,y=0,width=100,height=30), text="test", confidence=0.9, is_handwritten=False)],
        handwritten_regions=[],
        logo_regions=[BoundingBox(x=50, y=50, width=100, height=100)],
        table_regions=[],
        document_type=DocumentType.PAN_CARD,
    )
    
    morph_score = decision_service.calculate_morph_score(
        tamper_result, ocr_result, layout_result
    )
    
    assert morph_score.morph_score < 0.3
    assert morph_score.tamper_model_score == 0.1
    assert morph_score.texture_anomaly_score == 0.1


def test_calculate_morph_score_with_tampering(decision_service):
    tamper_result = TamperResult(
        tamper_confidence=0.8,
        tampered_regions=[BoundingBox(x=100, y=100, width=200, height=100)],
        texture_anomaly_score=0.7,
    )
    
    ocr_result = MagicMock()
    ocr_result.alignment_error_score = 0.6
    
    layout_result = LayoutResult(
        text_regions=[],
        handwritten_regions=[],
        logo_regions=[],
        table_regions=[],
        document_type=DocumentType.PAN_CARD,
    )
    
    morph_score = decision_service.calculate_morph_score(
        tamper_result, ocr_result, layout_result
    )
    
    expected = (
        0.35 * 0.8 +
        0.25 * 0.7 +
        0.20 * 0.6 +
        0.10 * 0.5 +
        0.10 * 0.0
    )
    
    assert abs(morph_score.morph_score - expected) < 0.01


def test_make_decision_reject_high_score(decision_service):
    morph_score = MorphScoreResult(
        morph_score=0.75,
        tamper_model_score=0.8,
        texture_anomaly_score=0.7,
        ocr_alignment_error_score=0.6,
        logo_mismatch_score=0.5,
        watermark_mismatch_score=0.3,
    )
    
    validation_result = ValidationResult(
        document_type=DocumentType.PAN_CARD,
        expected_layout={},
        mismatches=[],
        validation_score=0.8,
    )
    
    decision = decision_service.make_decision(morph_score, validation_result)
    
    assert decision.status.value == "rejected"
    assert len(decision.detected_issues) > 0


def test_make_decision_approve_low_score(decision_service):
    morph_score = MorphScoreResult(
        morph_score=0.2,
        tamper_model_score=0.1,
        texture_anomaly_score=0.1,
        ocr_alignment_error_score=0.1,
        logo_mismatch_score=0.1,
        watermark_mismatch_score=0.1,
    )
    
    validation_result = ValidationResult(
        document_type=DocumentType.PAN_CARD,
        expected_layout={},
        mismatches=[],
        validation_score=0.9,
    )
    
    decision = decision_service.make_decision(morph_score, validation_result)
    
    assert decision.status.value == "approved"
