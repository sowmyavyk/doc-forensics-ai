"""
Forensic Report Service

Provides detailed, human-readable explanations of document anomalies instead of just scores.
Each anomaly includes:
- Type (text_tampering, logo_mismatch, photo_tampering, etc.)
- Description (natural language explanation)
- Location (bounding box)
- Severity (HIGH, MEDIUM, LOW)
- Confidence score

Enhanced with:
- Semantic hashing for content integrity
- Field extraction with fuzzy matching vv
- Texture consistency analysis (LBP)
- Cognitive reasoning for decisions
"""

import cv2
import numpy as np
import hashlib
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from src.common.core.logging import get_logger

logger = get_logger(__name__)

# Optional imports for advanced analysis
try:
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Fuzzy string matching
try:
    from rapidfuzz import fuzz
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    try:
        from fuzzywuzzy import fuzz
        RAPIDFUZZ_AVAILABLE = True
    except ImportError:
        RAPIDFUZZ_AVAILABLE = False
except ImportError:
    SKLEARN_AVAILABLE = False


class Severity(Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class AnomalyType(Enum):
    TEXT_TAMPERING = "text_tampering"
    LOGO_MISMATCH = "logo_mismatch"
    PHOTO_TAMPERING = "photo_tampering"
    EDGE_TAMPERING = "edge_tampering"
    BLUR_DETECTED = "blur_detected"
    OVERLAY_DETECTED = "overlay_detected"
    COMPRESSION_ARTIFACT = "compression_artifact"
    NOISE_INCONSISTENCY = "noise_inconsistency"
    COLOR_INCONSISTENCY = "color_inconsistency"
    SPATIAL_MISMATCH = "spatial_mismatch"


@dataclass
class BoundingBox:
    x: int
    y: int
    width: int
    height: int
    
    def to_dict(self):
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


@dataclass
class Anomaly:
    """Single anomaly detected in the document"""
    type: AnomalyType
    description: str  # Human-readable explanation
    location: Optional[BoundingBox]
    severity: Severity
    confidence: float
    evidence: Dict = None  # Additional evidence for the anomaly
    
    def __post_init__(self):
        if self.evidence is None:
            self.evidence = {}


@dataclass
class ForensicReport:
    """Complete forensic analysis report"""
    decision: str  # APPROVED, REJECTED, NEEDS_REVIEW
    summary: str  # Short human-readable summary
    anomalies: List[Anomaly]
    overall_confidence: float
    document_type: str
    analysis_details: Dict


class TextTamperingDetector:
    """Detects text tampering: added, removed, overwritten text"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def analyze(self, image_path: str, ocr_words: List, template_features: Dict = None) -> List[Anomaly]:
        """Analyze text for tampering - smart mode when template is available"""
        anomalies = []
        
        img = cv2.imread(image_path)
        if img is None:
            return anomalies
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        has_template = template_features is not None
        
        # Analyze each OCR word for tampering indicators
        for word in ocr_words:
            if hasattr(word, 'bbox'):
                bbox = word.bbox
            else:
                bbox = word.get("bbox") if isinstance(word, dict) else None
            if not bbox:
                continue
            
            x, y, bbox_w, bbox_h = bbox.x, bbox.y, bbox.width, bbox.height
            
            # Skip very small regions
            if bbox_w < 10 or bbox_h < 5:
                continue
            
            # Extract region
            region = gray[y:y+bbox_h, x:x+bbox_w] if y+bbox_h <= h and x+bbox_w <= w else None
            if region is None or region.size == 0:
                continue
            
            # Only do aggressive standalone checks if NO template
            # With template, we rely on template comparison instead
            if not has_template:
                # Check 1: Character confidence (if available from OCR)
                if hasattr(word, 'confidence'):
                    ocr_confidence = word.confidence
                else:
                    ocr_confidence = word.get("confidence", 0.8) if isinstance(word, dict) else 0.8
                    
                if ocr_confidence < 0.5:
                    anomalies.append(Anomaly(
                        type=AnomalyType.TEXT_TAMPERING,
                        description=f"Low OCR confidence ({ocr_confidence:.0%}) suggests text may have been overwritten or is difficult to recognize",
                        location=BoundingBox(x, y, bbox_w, bbox_h),
                        severity=Severity.MEDIUM if ocr_confidence > 0.3 else Severity.HIGH,
                        confidence=1 - ocr_confidence,
                        evidence={"ocr_confidence": ocr_confidence}
                    ))
                    continue
                
                # Check 2: Stroke width inconsistency
                stroke_anomaly = self._detect_stroke_anomaly(region)
                if stroke_anomaly["is_anomalous"]:
                    anomalies.append(Anomaly(
                        type=AnomalyType.TEXT_TAMPERING,
                        description=f"Text characters in this region appear to have been typed at different times or with different fonts. The stroke widths vary unusually, which is a common sign of text overwriting or editing.",
                        location=BoundingBox(x, y, bbox_w, bbox_h),
                        severity=Severity.MEDIUM,
                        confidence=stroke_anomaly["confidence"],
                        evidence={"stroke_variance": stroke_anomaly["variance"], "what_happened": "inconsistent_stroke_widths_typing_different_times"}
                    ))
                
                # Check 3: Background inconsistency (inpainting artifacts)
                bg_anomaly = self._detect_background_anomaly(region)
                if bg_anomaly["is_anomalous"]:
                    # Generate specific explanation based on location
                    location_hint = self._get_location_hint(x, y, bbox_w, bbox_h, w, h)
                    anomalies.append(Anomaly(
                        type=AnomalyType.TEXT_TAMPERING,
                        description=f"Text in the {location_hint} of the document shows signs of being added or modified over existing content. The background texture in this area doesn't match natural document texture, suggesting possible text overwriting.",
                        location=BoundingBox(x, y, bbox_w, bbox_h),
                        severity=Severity.HIGH,
                        confidence=bg_anomaly["confidence"],
                        evidence={"bg_variance": bg_anomaly["variance"], "what_happened": "text_overwritten_or_added"}
                    ))
        
        return anomalies
    
    def _get_location_hint(self, x: int, y: int, w: int, h: int, img_w: int, img_h: int) -> str:
        """Generate human-readable location hint"""
        y_ratio = y / img_h
        x_ratio = x / img_w
        
        vertical = "top" if y_ratio < 0.33 else "middle" if y_ratio < 0.66 else "bottom"
        horizontal = "left" if x_ratio < 0.33 else "center" if x_ratio < 0.66 else "right"
        
        return f"{vertical}-{horizontal} region"
    
    def _detect_stroke_anomaly(self, region: np.ndarray) -> Dict:
        """Detect irregular stroke widths using edge analysis"""
        edges = cv2.Canny(region, 50, 150)
        
        # Find contours to estimate stroke width
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return {"is_anomalous": False, "confidence": 0.0, "variance": 0.0}
        
        widths = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h > 0:
                widths.append(w / h)  # aspect ratio as stroke indicator
        
        if len(widths) < 2:
            return {"is_anomalous": False, "confidence": 0.0, "variance": 0.0}
        
        variance = np.var(widths)
        is_anomalous = variance > 0.5  # Threshold
        
        return {
            "is_anomalous": is_anomalous,
            "confidence": min(variance, 1.0),
            "variance": float(variance)
        }
    
    def _detect_background_anomaly(self, region: np.ndarray) -> Dict:
        """Detect background inconsistencies using inpainting analysis"""
        # Estimate background by dilating
        kernel = np.ones((3, 3), np.uint8)
        bg_estimate = cv2.dilate(region, kernel, iterations=2)
        
        # Compare region to estimated background
        diff = cv2.absdiff(region, bg_estimate)
        
        # Calculate variance of difference
        variance = np.var(diff)
        
        is_anomalous = variance > 100  # Threshold
        confidence = min(variance / 200, 1.0)
        
        return {
            "is_anomalous": is_anomalous,
            "confidence": confidence,
            "variance": float(variance)
        }
    
    def _detect_alignment_anomaly(self, all_words: List, current_word: Dict) -> Dict:
        """Detect alignment inconsistencies"""
        if not all_words or len(all_words) < 2:
            return {"is_anomalous": False, "confidence": 0.0, "deviation": 0.0}
        
        # Get y-coordinates of all words
        y_coords = [w.bbox.y for w in all_words if w.bbox]
        if len(y_coords) < 2:
            return {"is_anomalous": False, "confidence": 0.0, "deviation": 0.0}
        
        y_variance = np.var(y_coords)
        deviation = y_variance / 1000  # Normalize
        
        is_anomalous = deviation > 0.3
        
        return {
            "is_anomalous": is_anomalous,
            "confidence": min(deviation, 1.0),
            "deviation": float(deviation)
        }


class LogoMismatchDetector:
    """Detects logo replacement, alteration, or missing"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def analyze(self, image_path: str, detected_logo_bbox: Optional[BoundingBox] = None, 
                template_features: Dict = None) -> List[Anomaly]:
        """Analyze logo region for mismatches"""
        anomalies = []
        
        img = cv2.imread(image_path)
        if img is None:
            return anomalies
        
        # If no logo detected
        if detected_logo_bbox is None:
            if template_features and template_features.get("has_logo"):
                anomalies.append(Anomaly(
                    type=AnomalyType.LOGO_MISMATCH,
                    description="The official logo that should appear on this type of document is completely missing. This is a strong indicator that this document may be fake or heavily modified.",
                    location=None,
                    severity=Severity.HIGH,
                    confidence=0.9,
                    evidence={"expected_logo": True, "what_happened": "logo_removed_or_document_not_authentic"}
                ))
            return anomalies
        
        # Extract logo region
        x, y, w, h = detected_logo_bbox.x, detected_logo_bbox.y, detected_logo_bbox.width, detected_logo_bbox.height
        logo_region = img[y:y+h, x:x+w] if h > 0 and w > 0 else None
        
        if logo_region is None or logo_region.size == 0:
            return anomalies
        
        # Check 1: Color histogram comparison
        color_anomaly = self._compare_color_histogram(logo_region, template_features)
        if color_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.LOGO_MISMATCH,
                description="The logo on this document has colors that don't match the official version. This suggests the logo may have been digitally altered or replaced with a fake one.",
                location=detected_logo_bbox,
                severity=Severity.HIGH,
                confidence=color_anomaly["confidence"],
                evidence={"histogram_similarity": color_anomaly["similarity"], "what_happened": "logo_colors_modified_or_replaced"}
            ))
        
        # Check 2: Edge structure comparison
        edge_anomaly = self._compare_edge_structure(logo_region, template_features)
        if edge_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.LOGO_MISMATCH,
                description="The logo's shape and edges appear different from the official document template. This could mean the logo was edited or copied from a different source.",
                location=detected_logo_bbox,
                severity=Severity.MEDIUM,
                confidence=edge_anomaly["confidence"],
                evidence={"edge_similarity": edge_anomaly["similarity"], "what_happened": "logo_shape_modified"}
            ))
        
        # Check 3: Noise analysis (splicing detection)
        noise_anomaly = self._detect_noise_inconsistency(logo_region, img)
        if noise_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.NOISE_INCONSISTENCY,
                description="Logo region has different noise characteristics than document background - possible pasted logo",
                location=detected_logo_bbox,
                severity=Severity.HIGH,
                confidence=noise_anomaly["confidence"],
                evidence={"noise_difference": noise_anomaly["difference"]}
            ))
        
        return anomalies
    
    def _compare_color_histogram(self, logo_region: np.ndarray, template_features: Dict) -> Dict:
        """Compare color histogram with template"""
        hsv = cv2.cvtColor(logo_region, cv2.COLOR_BGR2HSV)
        
        hist_h = cv2.calcHist([hsv], [0], None, [18], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256])
        
        hist_h = hist_h.flatten() / (hist_h.sum() + 1e-6)
        hist_s = hist_s.flatten() / (hist_s.sum() + 1e-6)
        
        # If no template, just check if logo exists and has reasonable colors
        if not template_features or "color_histogram" not in template_features:
            # Check if logo has meaningful color content
            color_variance = np.var(hist_h) + np.var(hist_s)
            is_anomalous = color_variance < 0.001  # Very uniform color is suspicious
            return {"is_anomalous": is_anomalous, "confidence": 0.6 if is_anomalous else 0.0, "similarity": 0.0}
        
        # Compare with template
        template_hist = np.array(template_features.get("color_histogram", []))
        if len(template_hist) == 0:
            return {"is_anomalous": False, "confidence": 0.0, "similarity": 0.0}
        
        # Simple correlation
        similarity = np.corrcoef(hist_h[:len(template_hist)], template_hist[:len(hist_h)])[0, 1]
        similarity = max(0, similarity) if not np.isnan(similarity) else 0
        
        is_anomalous = similarity < 0.7
        
        return {"is_anomalous": is_anomalous, "confidence": 1-similarity, "similarity": float(similarity)}
    
    def _compare_edge_structure(self, logo_region: np.ndarray, template_features: Dict) -> Dict:
        """Compare edge density and orientation"""
        gray = cv2.cvtColor(logo_region, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        edge_density = np.sum(edges > 0) / edges.size
        
        # Template comparison
        template_edge = template_features.get("edge_density") if template_features else None
        if template_edge is None:
            is_anomalous = edge_density < 0.02  # Very few edges = suspicious
            return {"is_anomalous": is_anomalous, "confidence": 0.5 if is_anomalous else 0.0, "similarity": 0.0}
        
        similarity = 1 - abs(edge_density - template_edge)
        is_anomalous = similarity < 0.7
        
        return {"is_anomalous": is_anomalous, "confidence": 1-similarity, "similarity": float(similarity)}
    
    def _detect_noise_inconsistency(self, region: np.ndarray, full_img: np.ndarray) -> Dict:
        """Detect noise inconsistency indicating splicing"""
        # Extract noise from region
        gray_region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).astype(np.float32)
        kernel = np.ones((5, 5)) / 25
        local_mean = cv2.filter2D(gray_region, -1, kernel)
        noise_region = gray_region - local_mean
        
        # Extract noise from surrounding area
        h, w = region.shape[:2]
        pad = 20
        if pad < full_img.shape[1] - w and pad < full_img.shape[0] - h:
            surrounding = full_img[max(0, region.shape[0]//2-pad):min(full_img.shape[0], region.shape[0]//2+pad),
                                   max(0, region.shape[1]//2-pad):min(full_img.shape[1], region.shape[1]//2+pad)]
            gray_surr = cv2.cvtColor(surrounding, cv2.COLOR_BGR2GRAY).astype(np.float32)
            local_mean_surr = cv2.filter2D(gray_surr, -1, kernel)
            noise_surr = gray_surr - local_mean_surr
            
            noise_diff = abs(noise_region.mean() - noise_surr.mean())
            difference = noise_diff / (noise_region.std() + 1e-6)
            
            is_anomalous = difference > 0.5
            return {"is_anomalous": is_anomalous, "confidence": min(difference, 1.0), "difference": float(difference)}
        
        return {"is_anomalous": False, "confidence": 0.0, "difference": 0.0}


class PhotoTamperingDetector:
    """Detects photo replacement, blurring, or splicing"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def analyze(self, image_path: str, detected_photo_bbox: Optional[BoundingBox] = None,
                template_features: Dict = None) -> List[Anomaly]:
        """Analyze photo region for tampering"""
        anomalies = []
        
        img = cv2.imread(image_path)
        if img is None:
            return anomalies
        
        if detected_photo_bbox is None:
            if template_features and template_features.get("has_photo"):
                anomalies.append(Anomaly(
                    type=AnomalyType.PHOTO_TAMPERING,
                    description="The person's photo that should be on this document is missing. This document may be a fake template without the proper photo.",
                    location=None,
                    severity=Severity.HIGH,
                    confidence=0.9,
                    evidence={"what_happened": "photo_missing_from_document"}
                ))
            return anomalies
        
        x, y, w, h = detected_photo_bbox.x, detected_photo_bbox.y, detected_photo_bbox.width, detected_photo_bbox.height
        photo_region = img[y:y+h, x:x+w] if h > 0 and w > 0 else None
        
        if photo_region is None or photo_region.size == 0:
            return anomalies
        
        # Check 1: Blur detection
        blur_anomaly = self._detect_blur(photo_region)
        if blur_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.BLUR_DETECTED,
                description="The photo on this document appears blurry or out-of-focus, which is unusual for official documents. This may indicate the photo was digitally added to hide evidence of tampering, or a low-quality photo was used as a replacement.",
                location=detected_photo_bbox,
                severity=Severity.HIGH,
                confidence=blur_anomaly["confidence"],
                evidence={"sharpness_ratio": blur_anomaly["sharpness_ratio"], "what_happened": "blurry_photo_hiding_tampering"}
            ))
        
        # Check 2: Sharpness inconsistency (photo sharper/blurrier than background)
        sharpness_anomaly = self._detect_sharpness_inconsistency(photo_region, img, detected_photo_bbox)
        if sharpness_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.PHOTO_TAMPERING,
                description="The photo has different clarity/sharpness than the rest of the document text. This suggests the photo was taken with a different camera or was added digitally after the document was created.",
                location=detected_photo_bbox,
                severity=Severity.MEDIUM,
                confidence=sharpness_anomaly["confidence"],
                evidence={"sharpness_diff": sharpness_anomaly["difference"], "what_happened": "photo_added_digitally_different_source"}
            ))
        
        # Check 3: Edge continuity around photo
        edge_anomaly = self._detect_edge_discontinuity(photo_region, img, detected_photo_bbox)
        if edge_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.EDGE_TAMPERING,
                description="There are visible edges or seams around the photo that don't look natural. This often happens when someone's photo is pasted onto a document using photo editing software.",
                location=detected_photo_bbox,
                severity=Severity.HIGH,
                confidence=edge_anomaly["confidence"],
                evidence={"discontinuity": edge_anomaly["discontinuity"], "what_happened": "photo_spliced_or_pasted_onto_document"}
            ))
        
        # Check 4: Color inconsistency
        color_anomaly = self._detect_color_inconsistency(photo_region, img)
        if color_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.COLOR_INCONSISTENCY,
                description="Photo color characteristics differ from document - possible color manipulation or replacement",
                location=detected_photo_bbox,
                severity=Severity.MEDIUM,
                confidence=color_anomaly["confidence"],
                evidence={"color_diff": color_anomaly["difference"]}
            ))
        
        return anomalies
    
    def _detect_blur(self, region: np.ndarray) -> Dict:
        """Detect if region is blurred"""
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        
        # Laplacian variance as blur measure
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        is_anomalous = laplacian_var < 50  # Low variance = blurred
        confidence = 1 - min(laplacian_var / 100, 1.0)
        
        return {
            "is_anomalous": is_anomalous,
            "confidence": confidence,
            "sharpness_ratio": laplacian_var / 100
        }
    
    def _detect_sharpness_inconsistency(self, region: np.ndarray, full_img: np.ndarray, bbox: BoundingBox) -> Dict:
        """Compare sharpness between photo and background"""
        gray_region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        photo_sharpness = cv2.Laplacian(gray_region, cv2.CV_64F).var()
        
        # Get background region (outside photo)
        h, w = full_img.shape[:2]
        bg_regions = []
        
        # Sample surrounding areas
        if bbox.y > 50:
            bg_regions.append(full_img[:bbox.y, :])
        if bbox.y + bbox.height < h - 50:
            bg_regions.append(full_img[bbox.y + bbox.height:, :])
        if bbox.x > 50:
            bg_regions.append(full_img[:, :bbox.x])
        if bbox.x + bbox.width < w - 50:
            bg_regions.append(full_img[:, bbox.x + bbox.width:])
        
        if not bg_regions:
            return {"is_anomalous": False, "confidence": 0.0, "difference": 0.0}
        
        bg_sharpness = []
        for bg in bg_regions:
            if bg.size > 0:
                gray_bg = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
                bg_sharpness.append(cv2.Laplacian(gray_bg, cv2.CV_64F).var())
        
        avg_bg_sharpness = np.mean(bg_sharpness) if bg_sharpness else photo_sharpness
        
        difference = abs(photo_sharpness - avg_bg_sharpness) / (avg_bg_sharpness + 1)
        is_anomalous = difference > 0.5  # 50% difference is suspicious
        
        return {
            "is_anomalous": is_anomalous,
            "confidence": min(difference, 1.0),
            "difference": float(difference)
        }
    
    def _detect_edge_discontinuity(self, region: np.ndarray, full_img: np.ndarray, bbox: BoundingBox) -> Dict:
        """Detect unnatural edges around region boundary"""
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Check edges at boundaries
        h, w = edges.shape
        top_edges = np.sum(edges[0:5, :] > 0)
        bottom_edges = np.sum(edges[h-5:h, :] > 0)
        left_edges = np.sum(edges[:, 0:5] > 0)
        right_edges = np.sum(edges[:, w-5:w] > 0)
        
        total_boundary = top_edges + bottom_edges + left_edges + right_edges
        expected_boundary = (w + h) * 2  # Rough expectation
        
        gap_ratio = total_boundary / (expected_boundary + 1e-6)
        
        # Too few edges at boundary = possible splicing
        is_anomalous = gap_ratio < 0.3
        gaps = 0
        if top_edges < w * 0.2:
            gaps += 1
        if bottom_edges < w * 0.2:
            gaps += 1
        if left_edges < h * 0.2:
            gaps += 1
        if right_edges < h * 0.2:
            gaps += 1
        
        return {
            "is_anomalous": is_anomalous,
            "confidence": 1 - gap_ratio,
            "gaps": gaps
        }
    
    def _detect_color_inconsistency(self, region: np.ndarray, full_img: np.ndarray) -> Dict:
        """Detect color inconsistency"""
        region_hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        region_mean = cv2.mean(region_hsv)[:3]
        
        full_hsv = cv2.cvtColor(full_img, cv2.COLOR_BGR2HSV)
        full_mean = cv2.mean(full_hsv)[:3]
        
        # Calculate difference
        diff = sum((a - b) ** 2 for a, b in zip(region_mean, full_mean)) ** 0.5
        max_diff = (180**2 + 255**2 + 255**2) ** 0.5
        
        normalized_diff = diff / max_diff
        is_anomalous = normalized_diff > 0.3
        
        return {
            "is_anomalous": is_anomalous,
            "confidence": normalized_diff,
            "difference": float(normalized_diff)
        }


class EdgeTamperingDetector:
    """Detects document edge manipulation"""
    
    def analyze(self, image_path: str) -> List[Anomaly]:
        """Analyze document edges for tampering"""
        anomalies = []
        
        img = cv2.imread(image_path)
        if img is None:
            return anomalies
        
        h, w = img.shape[:2]
        
        # Check 1: Document boundary completeness
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Find document contour
        edges = cv2.Canny(gray, 30, 100)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            anomalies.append(Anomaly(
                type=AnomalyType.EDGE_TAMPERING,
                description="No clear document boundary detected - possible severe cropping or scanning issue",
                location=None,
                severity=Severity.MEDIUM,
                confidence=0.7
            ))
            return anomalies
        
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        img_area = h * w
        
        # Check if document fills the image
        fill_ratio = area / img_area
        if fill_ratio < 0.7:
            anomalies.append(Anomaly(
                type=AnomalyType.EDGE_TAMPERING,
                description=f"Document occupies only {fill_ratio:.0%} of image - possible cropping or边缘裁剪",
                location=None,
                severity=Severity.MEDIUM,
                confidence=1 - fill_ratio,
                evidence={"fill_ratio": fill_ratio}
            ))
        
        # Check 2: Corner analysis
        corner_anomaly = self._analyze_corners(largest_contour, img)
        if corner_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.EDGE_TAMPERING,
                description="Document corners appear irregular or damaged",
                location=None,
                severity=Severity.LOW,
                confidence=corner_anomaly["confidence"],
                evidence={"corner_irregularity": corner_anomaly["value"]}
            ))
        
        # Check 3: Edge continuity
        edge_anomaly = self._check_edge_continuity(largest_contour, edges)
        if edge_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.EDGE_TAMPERING,
                description="Document edges have discontinuities - possible cutting or manipulation",
                location=None,
                severity=Severity.MEDIUM,
                confidence=edge_anomaly["confidence"],
                evidence={"broken_edges": edge_anomaly["breaks"]}
            ))
        
        return anomalies
    
    def _analyze_corners(self, contour: np.ndarray, img: np.ndarray) -> Dict:
        """Analyze corners for irregularities"""
        # Approximate contour
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        if len(approx) < 3:
            return {"is_anomalous": False, "confidence": 0.0, "value": 0.0}
        
        # Calculate corner angles
        angles = []
        for i in range(len(approx)):
            p1 = approx[i-1][0]
            p2 = approx[i][0]
            p3 = approx[(i+1) % len(approx)][0]
            
            v1 = p1 - p2
            v2 = p3 - p2
            
            angle = np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
            angles.append(np.degrees(angle))
        
        angle_variance = np.var(angles)
        
        # Expected: ~90 degrees for rectangular documents
        is_anomalous = abs(angle_variance - 100) > 50  # Variance far from 90^2
        
        return {
            "is_anomalous": is_anomalous,
            "confidence": min(angle_variance / 200, 1.0),
            "value": float(angle_variance)
        }
    
    def _check_edge_continuity(self, contour: np.ndarray, edges: np.ndarray) -> Dict:
        """Check for broken edges"""
        perimeter = cv2.arcLength(contour, True)
        
        # Sample points along contour
        num_samples = 100
        breaks = 0
        
        for i in range(num_samples):
            t = i / num_samples
            pt = contour[int(t * len(contour))][0]
            
            x, y = int(pt[0]), int(pt[1])
            if 0 <= y < edges.shape[0] and 0 <= x < edges.shape[1]:
                if edges[y, x] == 0:
                    breaks += 1
        
        break_ratio = breaks / num_samples
        is_anomalous = break_ratio > 0.1  # More than 10% gap
        
        return {
            "is_anomalous": is_anomalous,
            "confidence": break_ratio,
            "breaks": breaks
        }


class BlurOverlayDetector:
    """Detects blur artifacts and paint/overlay regions"""
    
    def analyze(self, image_path: str) -> List[Anomaly]:
        """Detect blur and overlay regions"""
        anomalies = []
        
        img = cv2.imread(image_path)
        if img is None:
            return anomalies
        
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Divide image into regions and check blur
        region_size = 100
        blur_regions = []
        
        for y in range(0, h - region_size, region_size):
            for x in range(0, w - region_size, region_size):
                region = gray[y:y+region_size, x:x+region_size]
                laplacian_var = cv2.Laplacian(region, cv2.CV_64F).var()
                
                if laplacian_var < 30:  # Very blurred
                    blur_regions.append({
                        "x": x, "y": y, "w": region_size, "h": region_size,
                        "sharpness": laplacian_var
                    })
        
        # If significant portion is blurred, flag it
        blur_ratio = len(blur_regions) * region_size * region_size / (h * w)
        
        if blur_ratio > 0.2:  # More than 20% blurred
            # Find largest blur region
            largest_blur = max(blur_regions, key=lambda r: r["sharpness"]) if blur_regions else None
            
            anomalies.append(Anomaly(
                type=AnomalyType.BLUR_DETECTED,
                description=f"Parts of this document appear blurred ({blur_ratio:.0%} of the content). This is often done to hide modifications or make it difficult to verify the original content. The blurring may be covering up text or images that were changed.",
                location=BoundingBox(
                    largest_blur["x"], largest_blur["y"], 
                    largest_blur["w"], largest_blur["h"]
                ) if largest_blur else None,
                severity=Severity.HIGH if blur_ratio > 0.4 else Severity.MEDIUM,
                confidence=blur_ratio,
                evidence={"blur_ratio": blur_ratio, "blur_regions": len(blur_regions), "what_happened": "blurring_to_hide_modifications"}
            ))
        
        # Check for uniform overlay (paint-over detection)
        overlay_anomaly = self._detect_uniform_overlay(img)
        if overlay_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.OVERLAY_DETECTED,
                description="Certain areas of this document have a flat, uniform color that doesn't match the natural document texture. This typically indicates someone used a digital paint tool or white-out to cover up original content and replace it with something else.",
                location=overlay_anomaly.get("location"),
                severity=Severity.HIGH,
                confidence=overlay_anomaly["confidence"],
                evidence={"uniformity": overlay_anomaly["uniformity"], "what_happened": "paint_over_to_cover_content"}
            ))
        
        # Check for compression artifacts
        compression_anomaly = self._detect_compression_artifacts(gray)
        if compression_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.COMPRESSION_ARTIFACT,
                description="Different parts of this document appear to have been compressed differently, suggesting that portions were edited or replaced. This commonly happens when someone adds content from another image to a document.",
                location=compression_anomaly.get("location"),
                severity=Severity.MEDIUM,
                confidence=compression_anomaly["confidence"],
                evidence={"artifact_regions": compression_anomaly["regions"], "what_happened": "content_pasted_from_different_image"}
            ))
        
        return anomalies
    
    def _detect_uniform_overlay(self, img: np.ndarray) -> Dict:
        """Detect regions with unusually uniform color (possible paint-over)"""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Check each channel variance
        h_var = np.var(hsv[:, :, 0])
        s_var = np.var(hsv[:, :, 1])
        v_var = np.var(hsv[:, :, 2])
        
        # Very low variance in all channels = suspicious
        if h_var < 10 and s_var < 10 and v_var < 100:
            # Find the region
            return {
                "is_anomalous": True,
                "confidence": 0.8,
                "uniformity": "low",
                "location": BoundingBox(x=0, y=0, width=img.shape[1], height=img.shape[0])
            }
        
        # Check local regions
        region_size = 50
        suspicious_regions = []
        
        for y in range(0, img.shape[0] - region_size, region_size):
            for x in range(0, img.shape[1] - region_size, region_size):
                region_hsv = hsv[y:y+region_size, x:x+region_size]
                local_var = np.var(region_hsv[:, :, 0]) + np.var(region_hsv[:, :, 1])
                
                if local_var < 5:  # Very uniform
                    suspicious_regions.append({"x": x, "y": y, "w": region_size, "h": region_size})
        
        if len(suspicious_regions) > 5:  # More than 5 very uniform regions
            largest = max(suspicious_regions, key=lambda r: r["w"] * r["h"])
            return {
                "is_anomalous": True,
                "confidence": min(len(suspicious_regions) / 20, 1.0),
                "uniformity": "local",
                "location": BoundingBox(largest["x"], largest["y"], largest["w"], largest["h"])
            }
        
        return {"is_anomalous": False, "confidence": 0.0, "uniformity": "normal"}
    
    def _detect_compression_artifacts(self, gray: np.ndarray) -> Dict:
        """Detect inconsistent compression artifacts"""
        # Check block-wise DCT coefficients
        block_size = 8
        artifacts = []
        
        for y in range(0, gray.shape[0] - block_size, block_size):
            for x in range(0, gray.shape[1] - block_size, block_size):
                block = gray[y:y+block_size, x:x+block_size].astype(np.float32)
                
                # Simple high-frequency content as proxy for compression
                dct = np.abs(np.fft.fft2(block))
                high_freq = np.mean(dct[4:, 4:])
                
                if high_freq < 1:  # Very low high-freq content = heavy compression
                    artifacts.append({"x": x, "y": y})
        
        # Check if there's variation in compression
        artifact_ratio = len(artifacts) * block_size * block_size / (gray.shape[0] * gray.shape[1])
        
        # Mix of compressed and uncompressed regions is suspicious
        if 0.1 < artifact_ratio < 0.9:
            first_half = len(artifacts) / 2
            second_half = len(artifacts) - first_half
            imbalance = abs(first_half - second_half) / max(len(artifacts), 1)
            
            if imbalance > 0.3:  # Very imbalanced
                return {
                    "is_anomalous": True,
                    "confidence": imbalance,
                    "regions": len(artifacts),
                    "location": BoundingBox(x=0, y=0, width=gray.shape[1], height=gray.shape[0])
                }
        
        return {"is_anomalous": False, "confidence": 0.0, "regions": 0}


class ForensicReportService:
    """Main service that orchestrates all detectors and generates reports"""
    
    def __init__(self):
        self.text_detector = TextTamperingDetector()
        self.logo_detector = LogoMismatchDetector()
        self.photo_detector = PhotoTamperingDetector()
        self.edge_detector = EdgeTamperingDetector()
        self.blur_overlay_detector = BlurOverlayDetector()
        self.cognitive_reasoner = CognitiveReasoner()
    
    async def generate_report(
        self,
        image_path: str,
        document_type: str,
        ocr_result: any = None,
        layout_result: any = None,
        template_features: Dict = None
    ) -> ForensicReport:
        """Generate complete forensic report"""
        
        logger.info("forensic_analysis_started", image_path=image_path, doc_type=document_type, has_template=template_features is not None)
        
        all_anomalies = []
        has_template = template_features is not None
        
        # Run comprehensive analysis based on whether template is available
        
        if has_template:
            # ===== TEMPLATE-BASED ANALYSIS (more accurate, fewer false positives) =====
            
            # 1. Overall similarity check using template features
            similarity_anomalies = await self._template_similarity_check(image_path, template_features)
            all_anomalies.extend(similarity_anomalies)
            
            # 2. Field-level comparison (text regions, positions)
            field_anomalies = self._compare_fields_with_template(
                ocr_result, layout_result, template_features
            )
            all_anomalies.extend(field_anomalies)
            
            # 3. Logo analysis with template comparison
            logo_bbox = None
            if layout_result and layout_result.logo_regions:
                logo_bbox = layout_result.logo_regions[0]
            logo_anomalies = self.logo_detector.analyze(image_path, logo_bbox, template_features)
            all_anomalies.extend(logo_anomalies)
            
            # 4. Header/Footer analysis
            header_footer_anomalies = self._analyze_header_footer(image_path, layout_result, template_features)
            all_anomalies.extend(header_footer_anomalies)
            
            # 5. Pattern analysis (watermarks, background patterns)
            pattern_anomalies = self._analyze_patterns(image_path, template_features)
            all_anomalies.extend(pattern_anomalies)
            
            # 6. Color palette comparison
            color_anomalies = self._compare_color_palette(image_path, template_features)
            all_anomalies.extend(color_anomalies)
            
            # 7. Edge density comparison
            edge_anomalies = self._compare_edge_density(image_path, template_features)
            all_anomalies.extend(edge_anomalies)
            
            # 8. Blur/overlay detection - more lenient when template available
            sample_count = template_features.get("template_samples", 1)
            if sample_count >= 2:
                # With 2+ template samples, use very lenient blur detection
                # Only flag extreme cases
                pass  # Skip blur detection with multiple templates - trust template comparison
            else:
                blur_anomalies = self.blur_overlay_detector.analyze(image_path)
                all_anomalies.extend(blur_anomalies)
            
        else:
            # ===== NO TEMPLATE - Use standalone detectors =====
            
            # 1. Text tampering detection (standalone)
            if ocr_result and ocr_result.words:
                text_anomalies = self.text_detector.analyze(
                    image_path, 
                    ocr_result.words,
                    None
                )
                all_anomalies.extend(text_anomalies)
            
            # 2. Logo detection
            logo_bbox = None
            if layout_result and layout_result.logo_regions:
                logo_bbox = layout_result.logo_regions[0]
            
            logo_anomalies = self.logo_detector.analyze(image_path, logo_bbox, None)
            all_anomalies.extend(logo_anomalies)
            
            # 3. Photo tampering detection
            photo_bbox = None
            if layout_result and hasattr(layout_result, 'photo_region'):
                photo_bbox = layout_result.photo_region
            
            photo_anomalies = self.photo_detector.analyze(image_path, photo_bbox, None)
            all_anomalies.extend(photo_anomalies)
            
            # 4. Edge tampering detection (standalone)
            edge_anomalies = self.edge_detector.analyze(image_path)
            all_anomalies.extend(edge_anomalies)
            
            # 5. Blur and overlay detection (standalone)
            blur_anomalies = self.blur_overlay_detector.analyze(image_path)
            all_anomalies.extend(blur_anomalies)
        
        # Aggregate and make decision
        report = self._create_report(
            anomalies=all_anomalies,
            document_type=document_type
        )
        
        logger.info(
            "forensic_analysis_complete",
            anomalies=len(all_anomalies),
            decision=report.decision
        )
        
        return report
    
    async def _template_similarity_check(self, image_path: str, template_features: Dict) -> List[Anomaly]:
        """Compare overall document similarity with template - with lenient thresholds"""
        import cv2
        anomalies = []
        
        img = cv2.imread(image_path)
        if img is None:
            return anomalies
        
        # Get sample count to determine how strict to be
        sample_count = template_features.get("template_samples", 1)
        
        # More lenient threshold when we have more samples
        base_threshold = 0.15 if sample_count >= 2 else 0.3
        
        # Compare color histogram
        h, w = img.shape[:2]
        hist_b = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist_g = cv2.calcHist([img], [1], None, [256], [0, 256])
        hist_r = cv2.calcHist([img], [2], None, [256], [0, 256])
        
        # Normalize
        hist_b = hist_b.flatten() / (h * w)
        hist_g = hist_g.flatten() / (h * w)
        hist_r = hist_r.flatten() / (h * w)
        
        template_hist = np.array(template_features.get("color_histogram", []))
        if len(template_hist) > 0:
            # Compare histograms with more lenient metric
            similarity_b = np.sum(np.minimum(hist_b[:len(template_hist)//3], template_hist[:len(template_hist)//3]))
            similarity_g = np.sum(np.minimum(hist_g[:len(template_hist)//3], template_hist[len(template_hist)//3:2*len(template_hist)//3]))
            similarity_r = np.sum(np.minimum(hist_r[:len(template_hist)//3], template_hist[2*len(template_hist)//3:]))
            avg_similarity = (similarity_b + similarity_g + similarity_r) / 3
            
            # Only flag as anomaly if very different (lenient threshold)
            if avg_similarity < base_threshold:
                anomalies.append(Anomaly(
                    type=AnomalyType.COLOR_INCONSISTENCY,
                    description=f"Overall color distribution differs significantly from template (similarity: {avg_similarity:.1%}). This could indicate the document was modified or is from a different source.",
                    location=BoundingBox(x=0, y=0, width=w, height=h),
                    severity=Severity.HIGH,
                    confidence=1 - avg_similarity,
                    evidence={"color_similarity": float(avg_similarity), "what_happened": "overall_color_mismatch_from_template"}
                ))
        
        return anomalies
    
    def _compare_fields_with_template(self, ocr_result, layout_result, template_features: Dict) -> List[Anomaly]:
        """Compare extracted fields with template fields - with lenient thresholds"""
        anomalies = []
        
        if not template_features:
            return anomalies
        
        # Get sample count for adaptive thresholds
        sample_count = template_features.get("template_samples", 1)
        
        # More lenient thresholds with more samples
        min_ratio = 0.3 if sample_count >= 2 else 0.5
        max_ratio = 3.0 if sample_count >= 2 else 2.0
        
        template_regions = template_features.get("text_regions", [])
        template_region_count = len(template_regions) if template_regions else 0
        
        # Get actual text regions from layout result
        actual_regions = 0
        if layout_result and hasattr(layout_result, 'text_regions'):
            actual_regions = len(layout_result.text_regions)
        
        # Compare region count with lenient thresholds
        if template_region_count > 0 and actual_regions > 0:
            ratio = actual_regions / template_region_count
            if ratio < min_ratio:
                anomalies.append(Anomaly(
                    type=AnomalyType.TEXT_TAMPERING,
                    description=f"Expected around {template_region_count} text regions based on template, but found only {actual_regions}. Some content may be missing or was removed.",
                    location=None,
                    severity=Severity.HIGH,
                    confidence=(min_ratio - ratio) / min_ratio,
                    evidence={"expected_regions": template_region_count, "actual_regions": actual_regions, "what_happened": "missing_text_regions"}
                ))
            elif ratio > max_ratio:
                anomalies.append(Anomaly(
                    type=AnomalyType.TEXT_TAMPERING,
                    description=f"Found {actual_regions} text regions but template has about {template_region_count}. Extra text may have been added.",
                    location=None,
                    severity=Severity.LOW,
                    confidence=min((ratio - 1) / 2, 0.5),
                    evidence={"expected_regions": template_region_count, "actual_regions": actual_regions, "what_happened": "extra_text_regions"}
                ))
        
        return anomalies
    
    def _analyze_header_footer(self, image_path: str, layout_result, template_features: Dict) -> List[Anomaly]:
        """Analyze header and footer regions"""
        import cv2
        anomalies = []
        
        img = cv2.imread(image_path)
        if img is None:
            return anomalies
        
        h, w = img.shape[:2]
        
        # Define header region (top 10%) and footer region (bottom 10%)
        header_region = img[:int(h*0.1), :]
        footer_region = img[int(h*0.9):, :]
        
        # Check template for expected header/footer
        structure = template_features.get("structure_hierarchy", {})
        
        # Compare header characteristics
        header_var = np.var(header_region)
        footer_var = np.var(footer_region)
        
        # If template has specific structure expectations
        if structure:
            # Check for header presence expectation
            expected_header_regions = structure.get("header_regions", 0)
            actual_header_text = 0
            if layout_result and hasattr(layout_result, 'text_regions'):
                for tr in layout_result.text_regions:
                    if hasattr(tr, 'bbox'):
                        if tr.bbox.y < h * 0.2:
                            actual_header_text += 1
            
            if expected_header_regions > 0 and actual_header_text == 0:
                anomalies.append(Anomaly(
                    type=AnomalyType.SPATIAL_MISMATCH,
                    description="Expected header content at the top of the document but found none. The header may have been removed or altered.",
                    location=BoundingBox(x=0, y=0, width=w, height=int(h*0.1)),
                    severity=Severity.MEDIUM,
                    confidence=0.7,
                    evidence={"what_happened": "header_missing_or_removed"}
                ))
        
        return anomalies
    
    def _analyze_patterns(self, image_path: str, template_features: Dict) -> List[Anomaly]:
        """Analyze document patterns (watermarks, background patterns)"""
        import cv2
        anomalies = []
        
        img = cv2.imread(image_path)
        if img is None:
            return anomalies
        
        # Check for watermark position from template
        watermark_pos = template_features.get("watermark_position")
        
        if watermark_pos:
            # Template expects a watermark - check if present
            # This is a simplified check
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Check for consistent watermark pattern (simplified)
            # In real implementation, you'd compare actual vs expected watermark
        
        # Check overall pattern consistency
        h, w = img.shape[:2]
        
        # Divide into grid and check consistency
        grid_size = 100
        variations = []
        
        for y in range(0, h - grid_size, grid_size):
            for x in range(0, w - grid_size, grid_size):
                region = img[y:y+grid_size, x:x+grid_size]
                variations.append(np.var(region))
        
        if variations:
            var_of_vars = np.var(variations)
            # More lenient threshold when template is available
            sample_count = template_features.get("template_samples", 1)
            threshold = 3000 if sample_count >= 2 else 1000
            
            if var_of_vars > threshold:
                anomalies.append(Anomaly(
                    type=AnomalyType.COMPRESSION_ARTIFACT,
                    description="Document shows inconsistent texture patterns across different regions. This could indicate different parts were edited or combined from different sources.",
                    location=None,
                    severity=Severity.LOW if sample_count >= 2 else Severity.MEDIUM,
                    confidence=min(var_of_vars / 8000, 0.6),
                    evidence={"pattern_variance": float(var_of_vars), "what_happened": "inconsistent_patterns_across_document"}
                ))
        
        return anomalies
    
    def _compare_color_palette(self, image_path: str, template_features: Dict) -> List[Anomaly]:
        """Compare dominant colors with template"""
        import cv2
        anomalies = []
        
        img = cv2.imread(image_path)
        if img is None:
            return anomalies
        
        # Simple color analysis without sklearn
        img_mean_b = np.mean(img[:, :, 0])
        img_mean_g = np.mean(img[:, :, 1])
        img_mean_r = np.mean(img[:, :, 2])
        
        overall_mean = (img_mean_b + img_mean_g + img_mean_r) / 3
        
        # Compare with template if available
        template_hist = template_features.get("color_histogram", [])
        if len(template_hist) > 0:
            # Flag if very different from typical document colors
            if overall_mean < 50 or overall_mean > 230:
                anomalies.append(Anomaly(
                    type=AnomalyType.COLOR_INCONSISTENCY,
                    description=f"Document color intensity is unusual (average: {overall_mean:.0f}). This may indicate heavy filtering or color manipulation.",
                    location=None,
                    severity=Severity.LOW,
                    confidence=abs(overall_mean - 128) / 128,
                    evidence={"avg_intensity": float(overall_mean), "what_happened": "unusual_color_intensity"}
                ))
        
        # Also do k-means if sklearn is available
        if SKLEARN_AVAILABLE:
            try:
                pixels = img.reshape(-1, 3)
                kmeans = KMeans(n_clusters=5, n_init=3, random_state=42)
                kmeans.fit(pixels)
                dominant_colors = kmeans.cluster_centers_
                # Could add more sophisticated color comparison here
            except:
                pass
        
        return anomalies
    
    def _compare_edge_density(self, image_path: str, template_features: Dict) -> List[Anomaly]:
        """Compare edge density with template"""
        import cv2
        anomalies = []
        
        img = cv2.imread(image_path)
        if img is None:
            return anomalies
        
        # Get sample count for adaptive thresholds
        sample_count = template_features.get("template_samples", 1)
        
        # More lenient thresholds with more samples
        min_ratio = 0.3 if sample_count >= 2 else 0.5
        max_ratio = 3.5 if sample_count >= 2 else 2.0
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        template_edge = template_features.get("edge_density")
        if template_edge and template_edge > 0:
            edge_diff = abs(edge_density - template_edge)
            edge_ratio = edge_density / template_edge
            
            # Only flag if significantly different (lenient threshold)
            if edge_ratio < min_ratio or edge_ratio > max_ratio:
                anomalies.append(Anomaly(
                    type=AnomalyType.EDGE_TAMPERING,
                    description=f"Edge content density ({edge_density:.3f}) differs significantly from template ({template_edge:.3f}). This suggests text or graphics may have been added or removed.",
                    location=None,
                    severity=Severity.LOW if sample_count >= 2 else Severity.MEDIUM,
                    confidence=min(edge_diff * 0.5, 0.6),
                    evidence={"actual_edge_density": float(edge_density), "template_edge_density": float(template_edge), "what_happened": "edge_content_changed"}
                ))
        
        return anomalies
    
    def _create_report(
        self,
        anomalies: List[Anomaly],
        document_type: str
    ) -> ForensicReport:
        """Create final report from anomalies"""
        
        # Count by severity
        high_severity = sum(1 for a in anomalies if a.severity == Severity.HIGH)
        medium_severity = sum(1 for a in anomalies if a.severity == Severity.MEDIUM)
        low_severity = sum(1 for a in anomalies if a.severity == Severity.LOW)
        
        # Make decision
        if high_severity > 0:
            decision = "REJECTED"
        elif medium_severity >= 3:
            decision = "REJECTED"
        elif medium_severity > 0:
            decision = "NEEDS_REVIEW"
        else:
            decision = "APPROVED"
        
        # Calculate confidence
        if anomalies:
            avg_confidence = sum(a.confidence for a in anomalies) / len(anomalies)
        else:
            avg_confidence = 1.0
        
        # Generate summary
        summary = self._generate_summary(anomalies, decision)
        
        # Sort anomalies by severity
        sorted_anomalies = sorted(
            anomalies,
            key=lambda a: (0 if a.severity == Severity.HIGH else 1 if a.severity == Severity.MEDIUM else 2, -a.confidence)
        )
        
        return ForensicReport(
            decision=decision,
            summary=summary,
            anomalies=sorted_anomalies,
            overall_confidence=avg_confidence,
            document_type=document_type,
            analysis_details={
                "high_severity_count": high_severity,
                "medium_severity_count": medium_severity,
                "low_severity_count": low_severity,
                "total_anomalies": len(anomalies)
            }
        )
    
    def _generate_summary(self, anomalies: List[Anomaly], decision: str) -> str:
        """Generate human-readable summary"""
        
        if not anomalies:
            return "Document appears authentic. No anomalies detected."
        
        # Group by type
        by_type = {}
        for a in anomalies:
            if a.type not in by_type:
                by_type[a.type] = []
            by_type[a.type].append(a)
        
        summary_parts = []
        
        # High severity issues first - provide more detail
        high_issues = [a for a in anomalies if a.severity == Severity.HIGH]
        if high_issues:
            high_summaries = []
            for a in high_issues:
                # Get first sentence of description
                desc = a.description.split('.')[0] if '.' in a.description else a.description
                high_summaries.append(desc)
            summary_parts.append(f"CRITICAL ISSUES ({len(high_issues)} found): {'; '.join(high_summaries[:2])}")
        
        # Medium severity
        medium_issues = [a for a in anomalies if a.severity == Severity.MEDIUM]
        if medium_issues:
            issue_types = list(set(a.type.value.replace("_", " ").title() for a in medium_issues))
            summary_parts.append(f"WARNING ({len(medium_issues)} concerns): {', '.join(issue_types)}")
        
        if decision == "REJECTED":
            return f"Document REJECTED as FAKE or TAMPERED. {' '.join(summary_parts)}"
        elif decision == "NEEDS_REVIEW":
            return f"Document needs manual verification. {' '.join(summary_parts)}"
        else:
            return f"Document appears legitimate. {' '.join(summary_parts)}" if summary_parts else "Document appears authentic."


class SemanticIntegrityChecker:
    """
    Semantic hashing for content integrity verification.
    Uses structural hash (MD5/BLAKE3) for byte-level and semantic features for meaning-level.
    """
    
    def create_structural_hash(self, image_path: str) -> str:
        """Create structural hash of image bytes"""
        with open(image_path, 'rb') as f:
            return hashlib.blake2b(f.read()).hexdigest()
    
    def create_semantic_fingerprint(self, ocr_text: str) -> Dict:
        """Create semantic fingerprint from OCR text"""
        if not ocr_text:
            return {"hash": "", "word_count": 0, "char_count": 0}
        
        # Simple semantic features (could be enhanced with embeddings)
        words = ocr_text.split()
        return {
            "hash": hashlib.md5(ocr_text.encode()).hexdigest(),
            "word_count": len(words),
            "char_count": len(ocr_text),
            "unique_words": len(set(words)),
            "avg_word_length": np.mean([len(w) for w in words]) if words else 0
        }
    
    def verify_integrity(self, original_text: str, test_text: str) -> Dict:
        """Double-layered validation: structural + semantic"""
        original_semantic = self.create_semantic_fingerprint(original_text)
        test_semantic = self.create_semantic_fingerprint(test_text)
        
        # Structural comparison
        structural_match = original_semantic["hash"] == test_semantic["hash"]
        
        # Semantic comparison (allow for minor variations)
        word_ratio = min(original_semantic["word_count"], test_semantic["word_count"]) / max(original_semantic["word_count"], test_semantic["word_count"]) if original_semantic["word_count"] > 0 else 0
        
        if not structural_match and word_ratio > 0.9:
            return {
                "status": "SUSPICIOUS",
                "reason": "Content visually altered but meaning preserved - sophisticated forgery",
                "confidence": 1 - word_ratio
            }
        
        return {
            "status": "MATCH" if structural_match else "TAMPERED",
            "reason": "Content matches original" if structural_match else "Content differs from original",
            "word_similarity": word_ratio
        }


class FieldExtractor:
    """
    Extracts and compares document fields using fuzzy matching.
    """
    
    def __init__(self):
        self.fuzzy_available = RAPIDFUZZ_AVAILABLE
    
    def extract_fields_from_ocr(self, ocr_words: List, layout_result) -> Dict[str, Dict]:
        """Extract fields from OCR results with position info"""
        fields = {}
        
        if not ocr_words:
            return fields
        
        # Group words by approximate line (y-coordinate)
        lines = {}
        for word in ocr_words:
            if hasattr(word, 'bbox'):
                y = word.bbox.y
            else:
                continue
            
            # Group by y position (within 20 pixels)
            line_key = y // 20
            if line_key not in lines:
                lines[line_key] = []
            lines[line_key].append(word)
        
        # Process each line
        for line_key, words in lines.items():
            text_parts = []
            for word in words:
                if hasattr(word, 'text'):
                    text_parts.append(word.text)
                elif isinstance(word, dict) and 'text' in word:
                    text_parts.append(word['text'])
            
            if text_parts:
                line_text = ' '.join(text_parts)
                
                # Try to extract key:value pairs
                if ':' in line_text or '=' in line_text:
                    separator = ':' if ':' in line_text else '='
                    if separator in line_text:
                        parts = line_text.split(separator, 1)
                        if len(parts) == 2:
                            key = parts[0].strip()
                            value = parts[1].strip()
                            if key and value and len(key) < 30:  # Reasonable field name
                                fields[key.lower()] = {
                                    "value": value,
                                    "text": line_text,
                                    "position": words[0].bbox.y if hasattr(words[0], 'bbox') else 0
                                }
        
        return fields
    
    def compare_fields(self, test_fields: Dict, template_fields: Dict) -> List[Dict]:
        """Compare fields with fuzzy matching"""
        results = []
        
        for field_name, expected in template_fields.items():
            if field_name not in test_fields:
                results.append({
                    "field": field_name,
                    "status": "missing",
                    "expected": expected.get("value", ""),
                    "found": None
                })
            else:
                found = test_fields[field_name]["value"]
                expected_value = expected.get("value", "")
                
                if self.fuzzy_available:
                    similarity = fuzz.ratio(expected_value.lower(), found.lower()) / 100.0
                else:
                    similarity = 1.0 if expected_value.lower() == found.lower() else 0.0
                
                if similarity < 0.85:
                    results.append({
                        "field": field_name,
                        "status": "mismatch",
                        "expected": expected_value,
                        "found": found,
                        "similarity": similarity
                    })
                else:
                    results.append({
                        "field": field_name,
                        "status": "match",
                        "value": found,
                        "similarity": similarity
                    })
        
        return results


class TextureAnalyzer:
    """
    Texture consistency analysis using Local Binary Patterns (LBP).
    Detects splicing by comparing texture patterns across regions.
    """
    
    def compute_lbp(self, gray: np.ndarray, radius: int = 1, n_points: int = 8) -> np.ndarray:
        """Compute Local Binary Pattern"""
        h, w = gray.shape
        lbp = np.zeros_like(gray)
        
        for y in range(radius, h - radius):
            for x in range(radius, w - radius):
                center = gray[y, x]
                code = 0
                
                for i in range(n_points):
                    angle = 2 * np.pi * i / n_points
                    px = int(round(x + radius * np.cos(angle)))
                    py = int(round(y - radius * np.sin(angle)))
                    
                    if gray[py, px] >= center:
                        code |= (1 << i)
                
                lbp[y, x] = code
        
        return lbp
    
    def analyze_texture_consistency(self, image_path: str, layout_result = None) -> Dict:
        """Analyze texture consistency across document regions"""
        img = cv2.imread(image_path)
        if img is None:
            return {"anomalies": [], "consistent": True}
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # Compute LBP for the whole image
        lbp = self.compute_lbp(gray)
        
        # Divide into regions and compare
        grid_size = min(200, h // 4)
        region_hists = []
        
        for y in range(0, h - grid_size, grid_size // 2):
            for x in range(0, w - grid_size, grid_size // 2):
                region_lbp = lbp[y:y+grid_size, x:x+grid_size]
                hist, _ = np.histogram(region_lbp.ravel(), bins=32, range=(0, 256), density=True)
                region_hists.append({
                    "x": x, "y": y,
                    "hist": hist,
                    "mean": np.mean(gray[y:y+grid_size, x:x+grid_size]),
                    "var": np.var(gray[y:y+grid_size, x:x+grid_size])
                })
        
        # Compare histograms between regions
        anomalies = []
        
        if len(region_hists) > 1:
            # Chi-square comparison between regions
            for i in range(len(region_hists)):
                for j in range(i + 1, len(region_hists)):
                    hist_i = region_hists[i]["hist"].astype(np.float32)
                    hist_j = region_hists[j]["hist"].astype(np.float32)
                    
                    chi2 = np.sum((hist_i - hist_j) ** 2 / (hist_i + hist_j + 1e-10))
                    
                    # Check intensity variance between regions
                    mean_diff = abs(region_hists[i]["mean"] - region_hists[j]["mean"])
                    
                    if chi2 > 10 and mean_diff > 30:
                        anomalies.append({
                            "region1": (region_hists[i]["x"], region_hists[i]["y"]),
                            "region2": (region_hists[j]["x"], region_hists[j]["y"]),
                            "chi_square": float(chi2),
                            "intensity_diff": float(mean_diff),
                            "reason": "texture_inconsistency"
                        })
        
        return {
            "anomalies": anomalies,
            "consistent": len(anomalies) < 3,
            "region_count": len(region_hists),
            "anomaly_count": len(anomalies)
        }


class CognitiveReasoner:
    """
    Multi-step cognitive analysis with structured reasoning.
    """
    
    def __init__(self):
        self.semantic_checker = SemanticIntegrityChecker()
        self.texture_analyzer = TextureAnalyzer()
    
    def analyze(self, image_path: str, ocr_text: str, template_ocr_text: str = None, 
                anomalies: List[Anomaly] = None) -> Dict:
        """Perform cognitive analysis on document"""
        
        reasoning = {
            "logical_consistency": [],
            "perceptual_anomalies": [],
            "confidence": 0.5,
            "explanation": [],
            "needs_review": False
        }
        
        # 1. Semantic integrity check
        if template_ocr_text and ocr_text:
            integrity = self.semantic_checker.verify_integrity(template_ocr_text, ocr_text)
            reasoning["logical_consistency"].append(integrity)
            
            if integrity["status"] == "SUSPICIOUS":
                reasoning["explanation"].append(
                    f"Content appears modified but maintains similar structure (word similarity: {integrity.get('word_similarity', 0):.1%})"
                )
                reasoning["needs_review"] = True
        
        # 2. Texture consistency
        texture_result = self.texture_analyzer.analyze_texture_consistency(image_path)
        if not texture_result["consistent"]:
            reasoning["perceptual_anomalies"].append({
                "type": "texture_inconsistency",
                "details": f"Found {texture_result['anomaly_count']} inconsistent regions"
            })
            reasoning["explanation"].append(
                f"Texture analysis detected {texture_result['anomaly_count']} suspicious regions with different patterns"
            )
            reasoning["needs_review"] = True
        
        # 3. Aggregate confidence based on existing anomalies
        if anomalies:
            high_severity = sum(1 for a in anomalies if a.severity == Severity.HIGH)
            medium_severity = sum(1 for a in anomalies if a.severity == Severity.MEDIUM)
            
            # Calculate confidence
            if high_severity > 0:
                reasoning["confidence"] = 0.9 + (high_severity * 0.02)
                reasoning["explanation"].append(f"Found {high_severity} critical anomaly type(s)")
            elif medium_severity > 0:
                reasoning["confidence"] = 0.6 + (medium_severity * 0.1)
                reasoning["explanation"].append(f"Found {medium_severity} medium severity concern(s)")
            else:
                reasoning["confidence"] = 0.3
                reasoning["explanation"].append("Document appears consistent with template")
        
        # 4. Generate final explanation
        if reasoning["explanation"]:
            reasoning["explanation"] = "; ".join(reasoning["explanation"])
        else:
            reasoning["explanation"] = "No significant issues detected"
        
        return reasoning
