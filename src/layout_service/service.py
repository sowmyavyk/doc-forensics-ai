"""
Layout Service - Transformer-based Document Layout Analysis

Uses LayoutLMv3 and deepdoctection for:
- Semantic layout analysis (titles, headers, tables, figures)
- Instance segmentation of document elements
- Reading order detection
- Multi-modal understanding (text + layout)
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import torch
from transformers import AutoProcessor, AutoModelForTokenClassification

from src.common.core.config import get_config
from src.common.core.exceptions import DocumentProcessingError
from src.common.core.logging import get_logger
from src.common.models.document import (
    BoundingBox,
    DocumentType,
    LayoutResult,
    TextRegion,
)

logger = get_logger(__name__)


@dataclass
class LayoutElement:
    """Represents a detected layout element"""
    category: str  # title, text, table, figure, header, footer, etc.
    bbox: BoundingBox
    confidence: float
    text: str = ""
    reading_order: int = 0


class DeepLayoutAnalyzer:
    """
    Deep learning-based layout analysis using transformers
    Wraps deepdoctection and LayoutLMv3
    """
    
    def __init__(self):
        self._analyzer = None
        self._layoutlm = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def _load_analyzer(self):
        """Load deepdoctection analyzer"""
        if self._analyzer is None:
            try:
                import deepdoctection as dd
                logger.info("loading_deepdoctection_layout_analyzer")
                self._analyzer = dd.get_dd_analyzer()
                logger.info("layout_analyzer_loaded")
            except ImportError:
                logger.warning("deepdoctection_not_available_using_fallback")
                self._analyzer = None
            except Exception as e:
                logger.warning("layout_analyzer_load_failed", error=str(e))
                self._analyzer = None
    
    def _load_layoutlm(self):
        """Load LayoutLMv3 for layout understanding"""
        if self._layoutlm is None:
            try:
                model_name = get_config().layout_service.model_name
                logger.info("loading_layoutlm", model=model_name)
                
                self._layoutlm = {
                    "processor": AutoProcessor.from_pretrained(model_name),
                    "model": AutoModelForTokenClassification.from_pretrained(model_name),
                }
                self._layoutlm["model"].to(self.device)
                self._layoutlm["model"].eval()
                
                logger.info("layoutlm_loaded")
            except Exception as e:
                logger.warning("layoutlm_load_failed", error=str(e))
                self._layoutlm = None
    
    def analyze(self, image_path: str, image: np.ndarray) -> List[LayoutElement]:
        """Analyze document layout"""
        elements = []
        
        # Try deepdoctection first
        self._load_analyzer()
        if self._analyzer is not None:
            try:
                elements = self._analyze_with_deepdoctection(image_path)
                if elements:
                    logger.info("layout_analysis_deepdoctection", elements=len(elements))
                    return elements
            except Exception as e:
                logger.warning("deepdoctection_failed", error=str(e))
        
        # Fallback to LayoutLM
        self._load_layoutlm()
        if self._layoutlm is not None:
            try:
                elements = self._analyze_with_layoutlm(image)
                if elements:
                    logger.info("layout_analysis_layoutlm", elements=len(elements))
                    return elements
            except Exception as e:
                logger.warning("layoutlm_failed", error=str(e))
        
        # Final fallback to OpenCV heuristics
        logger.info("using_opencv_heuristics")
        return self._analyze_with_opencv(image)
    
    def _analyze_with_deepdoctection(self, image_path: str) -> List[LayoutElement]:
        """Analyze using deepdoctection"""
        import deepdoctection as dd
        
        df = self._analyzer.analyze(image_path)
        
        elements = []
        for idx, dp in enumerate(df):
            if dp.layout:
                bbox = dp.layout.bounding_box
                elements.append(LayoutElement(
                    category=dp.layout.category_name,
                    bbox=BoundingBox(
                        x=int(bbox.x1),
                        y=int(bbox.y1),
                        width=int(bbox.width),
                        height=int(bbox.height),
                    ),
                    confidence=dp.layout.score if hasattr(dp.layout, 'score') else 0.9,
                    reading_order=idx,
                ))
        
        return elements
    
    def _analyze_with_layoutlm(self, image: np.ndarray) -> List[LayoutElement]:
        """Analyze using LayoutLMv3"""
        from PIL import Image as PILImage
        
        # Convert to PIL
        pil_image = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Process with LayoutLM
        encoding = self._layoutlm["processor"](pil_image, return_tensors="pt")
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        
        with torch.no_grad():
            outputs = self._layoutlm["model"](**encoding)
        
        # Get predictions
        predictions = outputs.logits.argmax(dim=-1)
        
        # Map predictions to categories
        id2label = self._layoutlm["model"].config.id2label
        
        elements = []
        words = encoding["input_ids"][0]
        
        for idx, pred_id in enumerate(predictions[0]):
            if pred_id > 0:
                category = id2label.get(pred_id.item(), "text")
                elements.append(LayoutElement(
                    category=category,
                    bbox=BoundingBox(x=0, y=0, width=0, height=0),
                    confidence=0.8,
                    reading_order=idx,
                ))
        
        return elements
    
    def _analyze_with_opencv(self, image: np.ndarray) -> List[LayoutElement]:
        """Fallback OpenCV-based analysis"""
        elements = []
        
        # Detect text regions
        text_regions = self._detect_text_regions(image)
        
        h, w = image.shape[:2]
        
        for idx, region in enumerate(text_regions):
            # Classify region position
            y_ratio = region["y"] / h
            
            if y_ratio < 0.1:
                category = "header"
            elif y_ratio > 0.9:
                category = "footer"
            elif region.get("is_large", False):
                category = "title"
            else:
                category = "text"
            
            elements.append(LayoutElement(
                category=category,
                bbox=BoundingBox(
                    x=region["x"],
                    y=region["y"],
                    width=region["width"],
                    height=region["height"],
                ),
                confidence=region.get("confidence", 0.7),
                reading_order=idx,
            ))
        
        return elements
    
    def _detect_text_regions(self, image: np.ndarray) -> List[Dict]:
        """Detect text regions using MSER and contours"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        thresh = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        h, w = image.shape[:2]
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 200 and area < (h * w * 0.4):
                x, y, cw, ch = cv2.boundingRect(cnt)
                aspect_ratio = cw / (ch + 1e-6)
                
                if 0.5 < aspect_ratio < 50 and ch > 5:
                    regions.append({
                        "x": x,
                        "y": y,
                        "width": cw,
                        "height": ch,
                        "confidence": 0.7,
                        "is_large": cw > w * 0.5,
                    })
        
        return regions


class LayoutService:
    """
    Main layout service using transformer-based analysis
    """
    
    def __init__(self):
        self.config = get_config().layout_service
        self.analyzer = DeepLayoutAnalyzer()
        self._document_classifier = None
    
    def _classify_document(self, elements: List[LayoutElement], image: np.ndarray) -> DocumentType:
        """Classify document type based on layout elements"""
        
        # Count element categories
        categories = {}
        for elem in elements:
            categories[elem.category] = categories.get(elem.category, 0) + 1
        
        h, w = image.shape[:2]
        
        # Heuristic classification based on layout
        if "table" in categories and categories["table"] > 0:
            return DocumentType.PASSPORT
        
        if "figure" in categories and categories.get("figure", 0) > 0:
            # Check for QR code patterns
            qr_regions = self._detect_qr_regions(image)
            if qr_regions:
                return DocumentType.AADHAR_CARD
        
        # Check for specific layouts
        header_count = categories.get("header", 0)
        footer_count = categories.get("footer", 0)
        
        if header_count > 0 and footer_count > 0:
            if categories.get("title", 0) > 0:
                return DocumentType.PAN_CARD
        
        return DocumentType.UNKNOWN
    
    def _detect_qr_regions(self, image: np.ndarray) -> List[BoundingBox]:
        """Detect QR code regions"""
        h, w = image.shape[:2]
        
        qr_regions = [
            image[0:int(h*0.15), int(w*0.75):],
            image[int(h*0.7):, 0:int(w*0.25)],
        ]
        
        detections = []
        for idx, roi in enumerate(qr_regions):
            if roi.size == 0:
                continue
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 80, 200)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for cnt in contours:
                approx = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
                if len(approx) == 4:
                    if idx == 0:
                        detections.append(BoundingBox(x=int(w*0.75), y=0, width=roi.shape[1], height=roi.shape[0]))
                    else:
                        detections.append(BoundingBox(x=0, y=int(h*0.7), width=roi.shape[1], height=roi.shape[0]))
        
        return detections
    
    def _detect_logos(self, image: np.ndarray) -> List[BoundingBox]:
        """Detect logo regions"""
        h, w = image.shape[:2]
        
        regions = [
            (0, 0, int(w*0.15), int(h*0.12)),
            (int(w*0.8), 0, int(w*0.2), int(h*0.15)),
        ]
        
        logos = []
        for x, y, rw, rh in regions:
            if rw > 0 and rh > 0:
                roi = image[y:y+rh, x:x+rw]
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(gray, 50, 150)
                edge_density = np.sum(edges > 0) / edges.size
                
                if edge_density > 0.08:
                    logos.append(BoundingBox(x=x, y=y, width=rw, height=rh))
        
        return logos
    
    async def process_layout(self, image_path: str) -> LayoutResult:
        logger.info("layout_detection_started", image_path=image_path)
        
        image = cv2.imread(image_path)
        if image is None:
            raise DocumentProcessingError(f"Failed to load image: {image_path}")
        
        # Deep learning-based layout analysis
        layout_elements = self.analyzer.analyze(image_path, image)
        
        # Convert to text regions
        text_regions = []
        handwritten_regions = []
        
        for elem in layout_elements:
            text_regions.append(TextRegion(
                bbox=elem.bbox,
                text=elem.text,
                confidence=elem.confidence,
                is_handwritten=elem.category == "signature",
            ))
        
        # Detect logos
        logo_regions = self._detect_logos(image)
        
        # Classify document type
        document_type = self._classify_document(layout_elements, image)
        
        result = LayoutResult(
            text_regions=text_regions,
            handwritten_regions=handwritten_regions,
            logo_regions=logo_regions,
            table_regions=[elem.bbox for elem in layout_elements if elem.category == "table"],
            document_type=document_type,
        )
        
        logger.info(
            "layout_detection_complete",
            document_type=document_type,
            text_regions=len(text_regions),
            logo_regions=len(logo_regions),
            layout_elements=len(layout_elements),
        )
        
        return result
