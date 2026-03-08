from typing import Optional

from pydantic import BaseModel, Field


class ExpectedLayout(BaseModel):
    text_regions_expected: int = 0
    logo_position: Optional[dict] = None
    watermark_expected: bool = False
    watermark_position: Optional[dict] = None
    allowed_handwriting_zones: list[dict] = Field(default_factory=list)
    security_pattern_regions: list[dict] = Field(default_factory=list)


class LogoTemplate(BaseModel):
    name: str
    similarity_threshold: float = 0.85
    expected_position: dict
    allowed_variations: list[str] = Field(default_factory=list)


class WatermarkTemplate(BaseModel):
    name: str
    pattern_type: str
    similarity_threshold: float = 0.80
    expected_position: dict
    opacity_range: tuple[float, float] = (0.1, 0.4)


class DocumentTemplate(BaseModel):
    document_type: str
    description: str
    layout: ExpectedLayout
    logo: Optional[LogoTemplate] = None
    watermark: Optional[WatermarkTemplate] = None
    security_features: list[str] = Field(default_factory=list)
    valid_regions: dict = Field(default_factory=dict)


class PageIndex(BaseModel):
    document_type: str
    page_index: int
    logo_coordinates: Optional[dict] = None
    text_block_positions: list[dict] = Field(default_factory=list)
    watermark_regions: list[dict] = Field(default_factory=list)
    template_hash: str


class KnowledgeBaseEntry(BaseModel):
    document_type: str
    template: DocumentTemplate
    page_indexes: list[PageIndex] = Field(default_factory=list)
    security_rules: list[str] = Field(default_factory=list)
    validation_rules: list[dict] = Field(default_factory=list)


class TemplateRule(BaseModel):
    rule_id: str
    rule_type: str
    description: str
    check_function: str
    severity: str = "error"
    parameters: dict = Field(default_factory=dict)
