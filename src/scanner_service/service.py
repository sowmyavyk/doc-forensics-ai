"""
Scanner Service - Enhanced with DocTr and deepdoctection

This service handles document preprocessing:
- Automatic deskewing (jdeskew)
- Document enhancement (DocTr)
- Perspective correction
- Image normalization
"""

import cv2
import numpy as np
from PIL import Image
from typing import Optional, Tuple
import torch

from src.common.core.config import get_config
from src.common.core.exceptions import DocumentProcessingError
from src.common.core.logging import get_logger
from src.common.models.document import ImageMetadata, NormalizedDocument

logger = get_logger(__name__)


class DocumentEnhancer:
    """
    Deep learning-based document enhancement using DocTr concepts
    """
    
    def __init__(self):
        self._deskewer = None
        self._enhancer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def _load_doc_tr(self):
        """Load DocTr-inspired enhancement model"""
        if self._enhancer is None:
            try:
                import deepdoctection as dd
                logger.info("loading_deepdoctection_models")
                # DocTr-inspired enhancement pipeline
                self._enhancer = dd.DocumentEnhancer()
                logger.info("doc_tr_loaded")
            except ImportError:
                logger.warning("deepdoctection_not_available_using_fallback")
                self._enhancer = None
            except Exception as e:
                logger.warning("doc_tr_load_failed", error=str(e))
                self._enhancer = None
    
    def enhance_document(self, img: np.ndarray) -> np.ndarray:
        """Enhance document using deep learning"""
        self._load_doc_tr()
        
        if self._enhancer is not None:
            try:
                enhanced = self._enhancer.enhance(img)
                return enhanced
            except Exception as e:
                logger.warning("enhancement_failed_using_fallback", error=str(e))
        
        # Fallback to CLAHE
        return self._apply_clahe(img)
    
    def _apply_clahe(self, img: np.ndarray) -> np.ndarray:
        """Apply CLAHE for contrast enhancement"""
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        enhanced = cv2.merge([l, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


class DocumentDeskewer:
    """
    Automatic document deskewing using deep learning (jdeskew approach)
    """
    
    def __init__(self):
        self._model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def _load_model(self):
        """Load deskewing model"""
        if self._model is None:
            try:
                # Try to load deepdoctection deskewer
                import deepdoctection as dd
                self._model = dd.get_deskewer("dctr")
                logger.info("deskewer_model_loaded")
            except ImportError:
                logger.warning("deepdoctection_not_available_using_cv")
                self._model = None
            except Exception as e:
                logger.warning("deskewer_load_failed", error=str(e))
                self._model = None
    
    def correct_skew(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Correct document skew
        Returns: (corrected_image, angle)
        """
        self._load_model()
        
        if self._model is not None:
            try:
                corrected, angle = self._model.deskew(img)
                return corrected, angle
            except Exception as e:
                logger.warning("deep_deskew_failed", error=str(e))
        
        # Fallback to OpenCV-based deskewing
        return self._deskew_opencv(img)
    
    def _deskew_opencv(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        """OpenCV-based deskewing fallback"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        coords = np.column_stack(np.where(gray > 0))
        if len(coords) == 0:
            return img, 0.0
        
        angle = cv2.minAreaRect(coords)[-1]
        
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        
        if abs(angle) > 0.5:
            (h, w) = img.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), 
                                  flags=cv2.INTER_CUBIC, 
                                  borderMode=cv2.BORDER_REPLICATE)
        
        return img, angle


class ScannerService:
    """
    Main scanner service with enhanced preprocessing
    """
    
    def __init__(self):
        self.config = get_config().scanner_service
        self.enhancer = DocumentEnhancer()
        self.deskewer = DocumentDeskewer()
    
    def _load_image(self, image_path: str) -> np.ndarray:
        img = cv2.imread(image_path)
        if img is None:
            raise DocumentProcessingError(f"Failed to load image: {image_path}")
        return img
    
    def _get_metadata(self, img: np.ndarray, image_path: str) -> ImageMetadata:
        height, width = img.shape[:2]
        channels = img.shape[2] if len(img.shape) > 2 else 1
        
        file_size = 0
        try:
            file_size = Image.open(image_path).size[0] * Image.open(image_path).size[1]
        except Exception:
            pass
        
        return ImageMetadata(
            width=width,
            height=height,
            channels=channels,
            format=image_path.rsplit(".", 1)[-1].lower(),
            file_size=file_size,
        )
    
    def _check_resolution(self, img: np.ndarray) -> Tuple[bool, dict]:
        height, width = img.shape[:2]
        dpi = 96
        min_width = self.config.min_resolution * 8.5
        min_height = self.config.min_resolution * 11
        
        return (width >= min_width or height >= min_height), {
            "current_width": width,
            "current_height": height,
            "estimated_dpi": dpi,
        }
    
    def _edge_detection(self, img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, self.config.edge_detection_threshold, 200)
        return edges
    
    def _find_document_contour(self, edges: np.ndarray) -> Optional[np.ndarray]:
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area < 10000:
            return None
        
        epsilon = 0.02 * cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)
        
        if len(approx) == 4:
            return approx
        return largest_contour
    
    def _perspective_transform(self, img: np.ndarray, contour: np.ndarray) -> np.ndarray:
        pts = contour.reshape(4, 2)
        
        def order_points(pts: np.ndarray) -> np.ndarray:
            rect = np.zeros((4, 2), dtype=np.float32)
            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]
            rect[2] = pts[np.argmax(s)]
            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]
            rect[3] = pts[np.argmax(diff)]
            return rect
        
        rect = order_points(pts)
        (tl, tr, br, bl) = rect
        
        width_A = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        width_B = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = int(max(width_A, width_B))
        
        height_A = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        height_B = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = int(max(height_A, height_B))
        
        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]
        ], dtype=np.float32)
        
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(img, M, (maxWidth, maxHeight))
        
        return warped
    
    def _normalize_image(self, img: np.ndarray) -> np.ndarray:
        target_dpi = self.config.target_resolution
        current_height, current_width = img.shape[:2]
        
        scale = target_dpi / 96
        new_width = int(current_width * scale)
        new_height = int(current_height * scale)
        
        if new_width > current_width or new_height > current_height:
            return cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        
        return img
    
    async def process_document(self, image_path: str, output_path: Optional[str] = None) -> NormalizedDocument:
        logger.info("scanner_processing_started", image_path=image_path)
        
        img = self._load_image(image_path)
        metadata = self._get_metadata(img, image_path)
        
        resolution_ok, res_info = self._check_resolution(img)
        if not resolution_ok:
            logger.warning("low_resolution_detected", **res_info)
        
        corrected = False
        perspective_applied = False
        skew_angle = 0.0
        
        # Step 1: Deep learning-based deskewing
        if self.config.perspective_correction_enabled:
            img, skew_angle = self.deskewer.correct_skew(img)
            if skew_angle != 0.0:
                corrected = True
                logger.info("document_deskewed", angle=skew_angle)
        
        # Step 2: Edge-based perspective correction (refinement)
        edges = self._edge_detection(img)
        contour = self._find_document_contour(edges)
        
        if contour is not None:
            img = self._perspective_transform(img, contour)
            perspective_applied = True
            corrected = True
        
        # Step 3: Deep learning-based enhancement
        img = self.enhancer.enhance_document(img)
        
        # Step 4: Normalize resolution
        img = self._normalize_image(img)
        
        if output_path is None:
            output_path = image_path.rsplit(".", 1)[0] + "_normalized.jpg"
        
        cv2.imwrite(output_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        logger.info(
            "scanner_processing_complete",
            output_path=output_path,
            corrected=corrected,
            perspective_applied=perspective_applied,
            skew_angle=skew_angle,
        )
        
        return NormalizedDocument(
            image_path=output_path,
            metadata=metadata,
            corrected=corrected,
            perspective_applied=perspective_applied,
        )
