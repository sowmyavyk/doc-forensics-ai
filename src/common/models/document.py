from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    APPROVED = "approved"
    REJECTED = "rejected"
    ERROR = "error"


class DocumentType(str, Enum):
    PAN_CARD = "pan_card"
    AADHAR_CARD = "aadhar_card"
    PASSPORT = "passport"
    DRIVING_LICENSE = "driving_license"
    BANK_STATEMENT = "bank_statement"
    UNKNOWN = "unknown"


class ProcessingStage(str, Enum):
    UPLOAD = "upload"
    SCANNING = "scanning"
    LAYOUT = "layout"
    OCR = "ocr"
    TAMPER_DETECTION = "tamper_detection"
    VALIDATION = "validation"
    DECISION = "decision"
    COMPLETE = "complete"


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)

    @property
    def points(self) -> list[tuple[int, int]]:
        return [
            (self.x, self.y),
            (self.x + self.width, self.y),
            (self.x + self.width, self.y + self.height),
            (self.x, self.y + self.height),
        ]


class TextRegion(BaseModel):
    bbox: BoundingBox
    text: str
    confidence: float
    is_handwritten: bool = False


class ImageMetadata(BaseModel):
    width: int
    height: int
    channels: int
    format: str
    file_size: int


class NormalizedDocument(BaseModel):
    image_path: str
    metadata: ImageMetadata
    corrected: bool = False
    perspective_applied: bool = False


class LayoutResult(BaseModel):
    text_regions: list[TextRegion] = Field(default_factory=list)
    handwritten_regions: list[TextRegion] = Field(default_factory=list)
    logo_regions: list[BoundingBox] = Field(default_factory=list)
    table_regions: list[BoundingBox] = Field(default_factory=list)
    document_type: DocumentType = DocumentType.UNKNOWN


class OCRResult(BaseModel):
    text: str
    words: list[TextRegion] = Field(default_factory=list)
    alignment_error_score: float = 0.0
    handwriting_region_score: float = 0.0
    text_overlay_score: float = 0.0


class TamperResult(BaseModel):
    tamper_heatmap_path: Optional[str] = None
    tamper_confidence: float = 0.0
    tampered_regions: list[BoundingBox] = Field(default_factory=list)
    texture_anomaly_score: float = 0.0


class LogoWatermarkResult(BaseModel):
    logo_similarity_score: float = 0.0
    logo_detected: bool = False
    logo_position: Optional[BoundingBox] = None
    watermark_similarity_score: float = 0.0
    watermark_detected: bool = False
    watermark_position: Optional[BoundingBox] = None


class ValidationResult(BaseModel):
    document_type: DocumentType
    expected_layout: dict = Field(default_factory=dict)
    mismatches: list[str] = Field(default_factory=list)
    validation_score: float = 0.0


class MorphScoreResult(BaseModel):
    morph_score: float = 0.0
    tamper_model_score: float = 0.0
    texture_anomaly_score: float = 0.0
    ocr_alignment_error_score: float = 0.0
    logo_mismatch_score: float = 0.0
    watermark_mismatch_score: float = 0.0
    structure_anomaly_score: float = 0.0
    template_confidence_score: float = 0.0


class DocumentAnalysisResult(BaseModel):
    document_id: str
    status: DocumentStatus
    document_type: DocumentType
    morph_score: Optional[MorphScoreResult] = None
    validation: Optional[ValidationResult] = None
    tamper_result: Optional[TamperResult] = None
    ocr_result: Optional[OCRResult] = None
    layout_result: Optional[LayoutResult] = None
    detected_issues: list[str] = Field(default_factory=list)
    processing_time_ms: int = 0
    forensic_report: Optional[dict] = None


class DecisionRequest(BaseModel):
    document_id: str
    morph_score: MorphScoreResult
    validation: ValidationResult
    tamper_result: TamperResult


class DecisionResponse(BaseModel):
    document_id: str
    status: DocumentStatus
    morph_score: float
    reason: str
    detected_issues: list[str]
