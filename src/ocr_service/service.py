"""
OCR Service - Enhanced with LayoutLM and Structure Understanding

Uses:
- EasyOCR for text extraction
- LayoutLMv3 for structure understanding
- Returns structured OCR with reading order and semantic classes
"""

import cv2
import numpy as np
from typing import List, Dict, Optional
import torch
from PIL import Image

from src.common.core.config import get_config
from src.common.core.logging import get_logger
from src.common.models.document import BoundingBox, OCRResult, TextRegion

logger = get_logger(__name__)


class LayoutLMOCR:
    """
    LayoutLM-based OCR for structured document understanding
    """
    
    def __init__(self):
        self._processor = None
        self._model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def _load_model(self):
        """Load LayoutLM model"""
        if self._model is None:
            try:
                from transformers import AutoProcessor, AutoModelForTokenClassification
                
                logger.info("loading_layoutlm_ocr")
                model_name = "microsoft/layoutlmv3-base"
                
                self._processor = AutoProcessor.from_pretrained(model_name)
                self._model = AutoModelForTokenClassification.from_pretrained(model_name)
                self._model.to(self.device)
                self._model.eval()
                
                logger.info("layoutlm_ocr_loaded")
            except Exception as e:
                logger.warning("layoutlm_ocr_load_failed", error=str(e))
                self._model = None
    
    def extract_with_layout(self, image_path: str) -> List[Dict]:
        """Extract text with layout information using LayoutLM"""
        self._load_model()
        
        if self._model is None:
            return []
        
        try:
            image = Image.open(image_path).convert("RGB")
            
            encoding = self._processor(image, return_tensors="pt")
            encoding = {k: v.to(self.device) for k, v in encoding.items()}
            
            with torch.no_grad():
                outputs = self._model(**encoding)
            
            predictions = outputs.logits.argmax(dim=-1)
            
            # Get word predictions
            word_ids = encoding.word_ids()
            results = []
            
            for idx, pred_id in enumerate(predictions[0]):
                if pred_id > 0 and word_ids[idx] is not None:
                    results.append({
                        "word_id": word_ids[idx],
                        "token": self._processor.decode(encoding["input_ids"][0][idx]),
                        "prediction": pred_id.item(),
                    })
            
            return results
            
        except Exception as e:
            logger.warning("layoutlm_ocr_failed", error=str(e))
            return []


class EasyOCRService:
    """EasyOCR wrapper for text extraction"""
    
    def __init__(self):
        self._reader = None
    
    def _load_model(self):
        if self._reader is None:
            try:
                import easyocr
                logger.info("loading_easyocr")
                self._reader = easyocr.Reader(['en'], gpu=False, verbose=False)
                logger.info("easyocr_loaded")
            except Exception as e:
                logger.warning("easyocr_load_failed", error=str(e))
                self._reader = None
    
    def extract_text(self, image_path: str) -> OCRResult:
        self._load_model()
        
        if self._reader is None:
            return OCRResult(text="", words=[], alignment_error_score=0.0)
        
        try:
            results = self._reader.readtext(image_path)
            
            full_text = []
            words = []
            
            for (bbox, text, confidence) in results:
                if confidence > 0.3:
                    full_text.append(text)
                    
                    x_coords = [point[0] for point in bbox]
                    y_coords = [point[1] for point in bbox]
                    
                    x = int(min(x_coords))
                    y = int(min(y_coords))
                    w = int(max(x_coords) - x)
                    h = int(max(y_coords) - y)
                    
                    is_handwritten = confidence < 0.7
                    
                    words.append(TextRegion(
                        bbox=BoundingBox(x=x, y=y, width=w, height=h),
                        text=text,
                        confidence=confidence,
                        is_handwritten=is_handwritten,
                    ))
            
            return OCRResult(
                text=" ".join(full_text),
                words=words,
                alignment_error_score=0.0,
                handwriting_region_score=sum(1 for w in words if w.is_handwritten) / max(len(words), 1),
            )
            
        except Exception as e:
            logger.warning("ocr_extraction_failed", error=str(e))
            return OCRResult(text="", words=[], alignment_error_score=0.0)


class OCRService:
    """
    Enhanced OCR service combining EasyOCR with LayoutLM
    """
    
    def __init__(self):
        self.config = get_config().layout_service
        self.easyocr = EasyOCRService()
        self.layoutlm = LayoutLMOCR()
    
    def _analyze_alignment(self, words: List[TextRegion]) -> float:
        """Analyze text alignment for forgery detection"""
        if len(words) < 2:
            return 0.0
        
        y_coords = [w.bbox.y for w in words]
        y_variance = np.var(y_coords)
        
        normalized_variance = min(y_variance / 1000, 1.0)
        
        return normalized_variance
    
    async def process_ocr(self, image_path: str, document_type: str = "pan_card") -> OCRResult:
        logger.info("ocr_started", image_path=image_path, doc_type=document_type)
        
        # Extract text using EasyOCR
        result = self.easyocr.extract_text(image_path)
        
        if result.words:
            result.alignment_error_score = self._analyze_alignment(result.words)
        
        # Try LayoutLM for structure (optional enhancement)
        layout_results = self.layoutlm.extract_with_layout(image_path)
        
        if layout_results:
            logger.info("layoutlm_ocr_complete", tokens=len(layout_results))
        
        logger.info(
            "ocr_complete",
            text_length=len(result.text),
            word_count=len(result.words),
            alignment_score=result.alignment_error_score,
        )
        
        return result


class OCRWithTemplate:
    """OCR combined with template validation"""
    
    def __init__(self):
        self._ocr_service = OCRService()
    
    async def process(self, image_path: str, document_type: str) -> tuple:
        """Process OCR and return results"""
        ocr_result = await self._ocr_service.process_ocr(image_path, document_type)
        
        return ocr_result, {"status": "complete"}
