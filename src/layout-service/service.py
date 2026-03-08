from typing import Any

import numpy as np
import torch
from transformers import AutoProcessor, AutoModelForObjectDetection

from src.common.core.config import get_config
from src.common.core.exceptions import DocumentProcessingError, ModelLoadError
from src.common.core.logging import get_logger
from src.common.models.document import (
    BoundingBox,
    DocumentType,
    LayoutResult,
    TextRegion,
)

logger = get_logger(__name__)


class LayoutService:
    def __init__(self):
        self.config = get_config().layout_service
        self._model = None
        self._processor = None

    def _load_model(self):
        if self._model is None:
            try:
                logger.info("loading_layout_model", model_name=self.config.model_name)
                self._processor = AutoProcessor.from_pretrained(self.config.model_name)
                self._model = AutoModelForObjectDetection.from_pretrained(self.config.model_name)
                self._model.eval()
                logger.info("layout_model_loaded")
            except Exception as e:
                raise ModelLoadError(f"Failed to load layout model: {str(e)}", self.config.model_name)

    def _detect_regions(self, image_path: str) -> dict[str, list[dict]]:
        from PIL import Image
        import cv2
        
        img = cv2.imread(image_path)
        if img is None:
            raise DocumentProcessingError(f"Failed to load image: {image_path}")
        
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        self._load_model()
        
        inputs = self._processor(images=pil_img, return_tensors="pt")
        
        with torch.no_grad():
            outputs = self._model(**inputs)
        
        target_sizes = torch.tensor([pil_img.size[::-1]])
        results = self._processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=self.config.confidence_threshold
        )[0]
        
        regions = {
            "text": [],
            "handwriting": [],
            "logo": [],
            "table": [],
        }
        
        model_labels = self._model.config.id2label
        
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            label_name = model_labels.get(label.item(), "").lower()
            box_coords = box.tolist()
            
            region = {
                "bbox": {
                    "x": int(box_coords[0]),
                    "y": int(box_coords[1]),
                    "width": int(box_coords[2] - box_coords[0]),
                    "height": int(box_coords[3] - box_coords[1]),
                },
                "confidence": float(score),
            }
            
            if "text" in label_name or "word" in label_name or "line" in label_name:
                regions["text"].append(region)
            elif "handwritten" in label_name or "signature" in label_name:
                regions["handwriting"].append(region)
            elif "logo" in label_name or "image" in label_name:
                regions["logo"].append(region)
            elif "table" in label_name or "figure" in label_name:
                regions["table"].append(region)
        
        return regions

    def _classify_handwriting(self, regions: list[dict], image_path: str) -> list[dict]:
        import cv2
        
        img = cv2.imread(image_path)
        
        for region in regions:
            bbox = region["bbox"]
            x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
            
            roi = img[y:y+h, x:x+w]
            
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / (w * h)
            
            region["edge_density"] = float(edge_density)
            region["is_handwritten"] = edge_density > 0.15
        
        return regions

    def _detect_document_type(self, regions: dict) -> DocumentType:
        text_count = len(regions.get("text", []))
        logo_count = len(regions.get("logo", []))
        
        if logo_count > 0:
            if text_count < 20:
                return DocumentType.PASSPORT
            elif text_count < 50:
                return DocumentType.PAN_CARD
            return DocumentType.AADHAR_CARD
        
        return DocumentType.UNKNOWN

    async def process_layout(self, image_path: str) -> LayoutResult:
        logger.info("layout_detection_started", image_path=image_path)
        
        regions = self._detect_regions(image_path)
        
        if self.config.handwritten_detection_enabled:
            regions["handwriting"] = self._classify_handwriting(
                regions.get("handwriting", []) + regions.get("text", []),
                image_path
            )
        
        text_regions = [
            TextRegion(
                bbox=BoundingBox(**r["bbox"]),
                text="",
                confidence=r["confidence"],
                is_handwritten=r.get("is_handwritten", False),
            )
            for r in regions.get("text", [])
        ]
        
        handwritten_regions = [
            TextRegion(
                bbox=BoundingBox(**r["bbox"]),
                text="",
                confidence=r["confidence"],
                is_handwritten=True,
            )
            for r in regions.get("handwriting", [])
            if r.get("is_handwritten", False)
        ]
        
        logo_regions = [
            BoundingBox(**r["bbox"])
            for r in regions.get("logo", [])
        ]
        
        table_regions = [
            BoundingBox(**r["bbox"])
            for r in regions.get("table", [])
        ]
        
        document_type = self._detect_document_type(regions)
        
        result = LayoutResult(
            text_regions=text_regions,
            handwritten_regions=handwritten_regions,
            logo_regions=logo_regions,
            table_regions=table_regions,
            document_type=document_type,
        )
        
        logger.info(
            "layout_detection_complete",
            document_type=document_type,
            text_regions=len(text_regions),
            logo_regions=len(logo_regions),
        )
        
        return result
