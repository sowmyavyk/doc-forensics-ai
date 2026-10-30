import pytest
from unittest.mock import MagicMock, patch

from src.rule_based.services.knowledge_service.service import KnowledgeService


@pytest.fixture
def knowledge_service():
    with patch('src.knowledge_service.service.get_config') as mock_config:
        mock_config.return_value.knowledge_service = MagicMock(
            data_path="./data/knowledge_base",
            cache_ttl_seconds=3600
        )
        service = KnowledgeService()
        return service


def test_get_template_pan_card(knowledge_service):
    template = knowledge_service.get_template("pan_card")
    
    assert template is not None
    assert template.document_type == "pan_card"
    assert template.layout.logo_position is not None
    assert template.logo is not None
    assert template.watermark is not None


def test_get_template_aadhar_card(knowledge_service):
    template = knowledge_service.get_template("aadhar_card")
    
    assert template is not None
    assert template.document_type == "aadhar_card"


def test_get_template_unknown(knowledge_service):
    template = knowledge_service.get_template("unknown_type")
    
    assert template is None


def test_get_page_index(knowledge_service):
    page_index = knowledge_service.get_page_index("pan_card", 0)
    
    assert page_index is not None
    assert page_index.document_type == "pan_card"
    assert page_index.page_index == 0
    assert page_index.logo_coordinates is not None


def test_validate_document_structure_valid(knowledge_service):
    from src.common.models.document import LayoutResult, DocumentType, TextRegion, BoundingBox
    
    layout_result = LayoutResult(
        text_regions=[
            TextRegion(bbox=BoundingBox(x=50, y=180, width=300, height=30), text="test", confidence=0.9, is_handwritten=False)
            for _ in range(15)
        ],
        handwritten_regions=[],
        logo_regions=[BoundingBox(x=50, y=50, width=100, height=100)],
        table_regions=[],
        document_type=DocumentType.PAN_CARD,
    )
    
    result = knowledge_service.validate_document_structure(DocumentType.PAN_CARD, layout_result)
    
    assert result.document_type == DocumentType.PAN_CARD
    assert result.validation_score > 0.5


def test_validate_document_structure_no_logo(knowledge_service):
    from src.common.models.document import LayoutResult, DocumentType, TextRegion, BoundingBox
    
    layout_result = LayoutResult(
        text_regions=[],
        handwritten_regions=[],
        logo_regions=[],
        table_regions=[],
        document_type=DocumentType.PAN_CARD,
    )
    
    result = knowledge_service.validate_document_structure(DocumentType.PAN_CARD, layout_result)
    
    assert result.document_type == DocumentType.PAN_CARD
    assert "Logo not detected" in result.mismatches


def test_get_security_rules(knowledge_service):
    rules = knowledge_service.get_security_rules("pan_card")
    
    assert len(rules) > 0
    assert any("logo" in rule.lower() for rule in rules)
