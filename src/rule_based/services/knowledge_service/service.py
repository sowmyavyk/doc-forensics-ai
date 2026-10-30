import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from src.common.core.config import get_config
from src.common.core.logging import get_logger
from src.common.models.document import DocumentType, ValidationResult
from src.common.models.knowledge import (
    DocumentTemplate,
    ExpectedLayout,
    KnowledgeBaseEntry,
    LogoTemplate,
    PageIndex,
    WatermarkTemplate,
)
from src.common.rag.engine import KnowledgeBaseRAG, RAGEngine
from src.common.models.rag import RetrievalMethod

logger = get_logger(__name__)


class KnowledgeService:
    def __init__(self):
        self.config = get_config().knowledge_service
        self._knowledge_base: dict[str, KnowledgeBaseEntry] = {}
        self._initialized = False
        self.rag_engine: Optional[KnowledgeBaseRAG] = None
    
    def _get_rag_engine(self) -> KnowledgeBaseRAG:
        if self.rag_engine is None:
            self.rag_engine = KnowledgeBaseRAG()
        return self.rag_engine

    def _initialize_knowledge_base(self) -> None:
        if self._initialized:
            return
        
        logger.info("initializing_knowledge_base")
        
        self._knowledge_base = {
            "pan_card": KnowledgeBaseEntry(
                document_type="pan_card",
                template=DocumentTemplate(
                    document_type="pan_card",
                    description="Permanent Account Number Card",
                    layout=ExpectedLayout(
                        text_regions_expected=15,
                        logo_position={"x": 50, "y": 50, "width": 100, "height": 100},
                        watermark_expected=True,
                        watermark_position={"x": 200, "y": 300, "width": 400, "height": 200},
                        allowed_handwriting_zones=[
                            {"x": 100, "y": 400, "width": 300, "height": 80},
                        ],
                    ),
                    logo=LogoTemplate(
                        name="income_tax_logo",
                        similarity_threshold=0.85,
                        expected_position={"x": 50, "y": 50, "width": 100, "height": 100},
                        allowed_variations=["color", "grayscale"],
                    ),
                    watermark=WatermarkTemplate(
                        name="pan_watermark",
                        pattern_type="text",
                        similarity_threshold=0.80,
                        expected_position={"x": 200, "y": 300, "width": 400, "height": 200},
                        opacity_range=(0.1, 0.3),
                    ),
                    security_features=["hologram", "micro_text", "guilloche_pattern"],
                ),
                page_indexes=[
                    PageIndex(
                        document_type="pan_card",
                        page_index=0,
                        logo_coordinates={"x": 50, "y": 50, "width": 100, "height": 100},
                        text_block_positions=[
                            {"x": 50, "y": 180, "width": 300, "height": 30},
                            {"x": 50, "y": 220, "width": 400, "height": 30},
                        ],
                        watermark_regions=[
                            {"x": 200, "y": 300, "width": 400, "height": 200},
                        ],
                        template_hash="abc123",
                    ),
                ],
                security_rules=[
                    "Logo must be present in top-left region",
                    "Watermark should be visible under light",
                    "No handwritten text outside signature area",
                ],
                validation_rules=[
                    {"rule": "logo_position_check", "threshold": 50},
                    {"rule": "watermark_presence", "required": True},
                ],
            ),
            "aadhar_card": KnowledgeBaseEntry(
                document_type="aadhar_card",
                template=DocumentTemplate(
                    document_type="aadhar_card",
                    description="Unique Identification Authority of India Card",
                    layout=ExpectedLayout(
                        text_regions_expected=25,
                        logo_position={"x": 30, "y": 30, "width": 80, "height": 80},
                        watermark_expected=True,
                        watermark_position={"x": 150, "y": 250, "width": 500, "height": 300},
                        allowed_handwriting_zones=[],
                    ),
                    logo=LogoTemplate(
                        name="uidai_logo",
                        similarity_threshold=0.85,
                        expected_position={"x": 30, "y": 30, "width": 80, "height": 80},
                        allowed_variations=["color"],
                    ),
                    watermark=WatermarkTemplate(
                        name="aadhar_watermark",
                        pattern_type="both",
                        similarity_threshold=0.80,
                        expected_position={"x": 150, "y": 250, "width": 500, "height": 300},
                        opacity_range=(0.15, 0.35),
                    ),
                    security_features=["hologram", "qr_code", "guilloche_pattern"],
                ),
                page_indexes=[
                    PageIndex(
                        document_type="aadhar_card",
                        page_index=0,
                        logo_coordinates={"x": 30, "y": 30, "width": 80, "height": 80},
                        text_block_positions=[],
                        watermark_regions=[],
                        template_hash="def456",
                    ),
                ],
                security_rules=[
                    "UIDAI logo must be present",
                    "QR code should be scannable",
                    "Photo should be on right side",
                ],
                validation_rules=[],
            ),
            "passport": KnowledgeBaseEntry(
                document_type="passport",
                template=DocumentTemplate(
                    document_type="passport",
                    description="Indian Passport",
                    layout=ExpectedLayout(
                        text_regions_expected=30,
                        logo_position={"x": 50, "y": 30, "width": 60, "height": 60},
                        watermark_expected=True,
                        watermark_position={"x": 100, "y": 150, "width": 400, "height": 250},
                        allowed_handwriting_zones=[],
                    ),
                    logo=LogoTemplate(
                        name="emblem_logo",
                        similarity_threshold=0.90,
                        expected_position={"x": 50, "y": 30, "width": 60, "height": 60},
                        allowed_variations=["color", "grayscale"],
                    ),
                    watermark=WatermarkTemplate(
                        name="passport_watermark",
                        pattern_type="emblem",
                        similarity_threshold=0.85,
                        expected_position={"x": 100, "y": 150, "width": 400, "height": 250},
                        opacity_range=(0.1, 0.25),
                    ),
                    security_features=["lamination", "biometric_chip", "machine_readable_zone"],
                ),
                page_indexes=[
                    PageIndex(
                        document_type="passport",
                        page_index=0,
                        logo_coordinates={"x": 50, "y": 30, "width": 60, "height": 60},
                        text_block_positions=[],
                        watermark_regions=[],
                        template_hash="ghi789",
                    ),
                ],
                security_rules=[
                    "Emblem must be present",
                    "MRZ should be at bottom",
                    "Page number should be consistent",
                ],
                validation_rules=[],
            ),
        }
        
        self._initialized = True
        logger.info("knowledge_base_initialized", templates=len(self._knowledge_base))

    def get_template(self, document_type: str) -> Optional[DocumentTemplate]:
        self._initialize_knowledge_base()
        entry = self._knowledge_base.get(document_type)
        return entry.template if entry else None

    def get_page_index(self, document_type: str, page_index: int = 0) -> Optional[PageIndex]:
        self._initialize_knowledge_base()
        entry = self._knowledge_base.get(document_type)
        if entry:
            for page in entry.page_indexes:
                if page.page_index == page_index:
                    return page
        return None

    def validate_document_structure(
        self,
        detected_type: DocumentType,
        layout_result: Any,
    ) -> ValidationResult:
        self._initialize_knowledge_base()
        
        doc_type_str = detected_type.value if detected_type != DocumentType.UNKNOWN else "pan_card"
        template = self.get_template(doc_type_str)
        
        if not template:
            return ValidationResult(
                document_type=detected_type,
                expected_layout={},
                mismatches=["Unknown document type"],
                validation_score=0.0,
            )
        
        mismatches = []
        score = 1.0
        
        expected_text_regions = template.layout.text_regions_expected
        actual_text_regions = len(layout_result.text_regions)
        
        if actual_text_regions > 0:
            ratio = actual_text_regions / expected_text_regions
            if ratio < 0.3:
                mismatches.append(
                    f"Text region count very low: expected ~{expected_text_regions}, got {actual_text_regions}"
                )
                score -= 0.2
        else:
            mismatches.append("No text regions detected")
            score -= 0.3
        
        if template.layout.logo_position and not layout_result.logo_regions:
            mismatches.append("Logo not detected in expected region")
            score -= 0.15
        
        if template.layout.watermark_expected:
            score -= 0.05
            mismatches.append("Watermark check not implemented (informational only)")
        
        if detected_type == DocumentType.AADHAR_CARD:
            if len(layout_result.logo_regions) >= 1:
                score += 0.1
        
        score = max(0.0, min(score, 1.0))
        
        return ValidationResult(
            document_type=detected_type,
            expected_layout={
                "text_regions_expected": expected_text_regions,
                "logo_position": template.layout.logo_position,
                "watermark_position": template.layout.watermark_position,
            },
            mismatches=mismatches,
            validation_score=score,
        )

    def get_logo_template(self, document_type: str) -> Optional[LogoTemplate]:
        template = self.get_template(document_type)
        return template.logo if template else None

    def get_watermark_template(self, document_type: str) -> Optional[WatermarkTemplate]:
        template = self.get_template(document_type)
        return template.watermark if template else None

    def get_security_rules(self, document_type: str) -> list[str]:
        self._initialize_knowledge_base()
        entry = self._knowledge_base.get(document_type)
        return entry.security_rules if entry else []

    def retrieve_with_rag(
        self,
        document_type: str,
        features: dict,
    ) -> tuple[Optional[DocumentTemplate], float]:
        rag = self._get_rag_engine()
        return rag.retrieve_document_template(document_type, features)

    def validate_with_rag_rules(
        self,
        document_type: str,
        features: dict,
    ) -> dict:
        rag = self._get_rag_engine()
        return rag.validate_with_retrieved_rules(document_type, features)
