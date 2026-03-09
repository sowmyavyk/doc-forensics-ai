"""
Forensic Report Service

Provides detailed, human-readable explanations of document anomalies instead of just scores.
Each anomaly includes:
- Type (text_tampering, logo_mismatch, photo_tampering, etc.)
- Description (natural language explanation)
- Location (bounding box)
- Severity (HIGH, MEDIUM, LOW)
- Confidence score
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from src.common.core.logging import get_logger

logger = get_logger(__name__)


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
    
    def analyze(self, image_path: str, ocr_words: List, template_features: Dict = None) -> List[Anomaly text regions for tampering]:
        """Analyze"""
        anomalies = []
        
        img = cv2.imread(image_path)
        if img is None:
            return anomalies
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Analyze each OCR word for tampering indicators
        for word in ocr_words:
            bbox = word.get("bbox")
            if not bbox:
                continue
            
            x, y, w, h = bbox.x, bbox.y, bbox.width, bbox.height
            
            # Skip very small regions
            if w < 10 or h < 5:
                continue
            
            # Extract region
            region = gray[y:y+h, x:x+w] if y+h <= gray.shape[0] and x+w <= gray.shape[1] else None
            if region is None or region.size == 0:
                continue
            
            # Check 1: Character confidence (if available from OCR)
            ocr_confidence = word.get("confidence", 0.8)
            if ocr_confidence < 0.5:
                anomalies.append(Anomaly(
                    type=AnomalyType.TEXT_TAMPERING,
                    description=f"Low OCR confidence ({ocr_confidence:.0%}) suggests text may have been overwritten or is difficult to recognize",
                    location=BoundingBox(x, y, w, h),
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
                    description=f"Irregular stroke widths detected in text region - possible text overwriting or manipulation",
                    location=BoundingBox(x, y, w, h),
                    severity=Severity.MEDIUM,
                    confidence=stroke_anomaly["confidence"],
                    evidence={"stroke_variance": stroke_anomaly["variance"]}
                ))
            
            # Check 3: Background inconsistency (inpainting artifacts)
            bg_anomaly = self._detect_background_anomaly(region)
            if bg_anomaly["is_anomalous"]:
                anomalies.append(Anomaly(
                    type=AnomalyType.TEXT_TAMPERING,
                    description="Background texture inconsistency suggests text may have been added over existing content",
                    location=BoundingBox(x, y, w, h),
                    severity=Severity.HIGH,
                    confidence=bg_anomaly["confidence"],
                    evidence={"bg_variance": bg_anomaly["variance"]}
                ))
            
            # Check 4: Alignment anomaly
            if len(ocr_words) > 1:
                alignment_anomaly = self._detect_alignment_anomaly(ocr_words, word)
                if alignment_anomaly["is_anomalous"]:
                    anomalies.append(Anomaly(
                        type=AnomalyType.TEXT_TAMPERING,
                        description="Text alignment irregularity detected - possible text insertion or manipulation",
                        location=BoundingBox(x, y, w, h),
                        severity=Severity.LOW,
                        confidence=alignment_anomaly["confidence"],
                        evidence={"alignment_deviation": alignment_anomaly["deviation"]}
                    ))
        
        return anomalies
    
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
                    description="Expected logo is missing from the document - possible template mismatch or logo removal",
                    location=None,
                    severity=Severity.HIGH,
                    confidence=0.9,
                    evidence={"expected_logo": True}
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
                description="Logo color distribution differs significantly from template - possible logo replacement",
                location=detected_logo_bbox,
                severity=Severity.HIGH,
                confidence=color_anomaly["confidence"],
                evidence={"histogram_similarity": color_anomaly["similarity"]}
            ))
        
        # Check 2: Edge structure comparison
        edge_anomaly = self._compare_edge_structure(logo_region, template_features)
        if edge_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.LOGO_MISMATCH,
                description="Logo edge pattern differs from expected template - possible logo alteration",
                location=detected_logo_bbox,
                severity=Severity.MEDIUM,
                confidence=edge_anomaly["confidence"],
                evidence={"edge_similarity": edge_anomaly["similarity"]}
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
                    description="Expected photo is missing from the document",
                    location=None,
                    severity=Severity.HIGH,
                    confidence=0.9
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
                description="Photo appears blurred compared to document background - possible blur to hide manipulation or use of low-quality replacement",
                location=detected_photo_bbox,
                severity=Severity.HIGH,
                confidence=blur_anomaly["confidence"],
                evidence={"sharpness_ratio": blur_anomaly["sharpness_ratio"]}
            ))
        
        # Check 2: Sharpness inconsistency (photo sharper/blurrier than background)
        sharpness_anomaly = self._detect_sharpness_inconsistency(photo_region, img, detected_photo_bbox)
        if sharpness_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.PHOTO_TAMPERING,
                description="Photo sharpness differs significantly from document background - possible photo replacement",
                location=detected_photo_bbox,
                severity=Severity.MEDIUM,
                confidence=sharpness_anomaly["confidence"],
                evidence={"sharpness_diff": sharpness_anomaly["difference"]}
            ))
        
        # Check 3: Edge continuity around photo
        edge_anomaly = self._detect_edge_discontinuity(photo_region, img, detected_photo_bbox)
        if edge_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.EDGE_TAMPERING,
                description="Unnatural edges detected around photo boundary - possible photo splicing",
                location=detected_photo_bbox,
                severity=Severity.HIGH,
                confidence=edge_anomaly["confidence"],
                evidence={"edge_gaps": edge_anomaly["gaps"]}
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
                description=f"Multiple blurred regions detected ({blur_ratio:.0%} of document) - possible attempt to hide manipulation through blur",
                location=BoundingBox(
                    largest_blur["x"], largest_blur["y"], 
                    largest_blur["w"], largest_blur["h"]
                ) if largest_blur else None,
                severity=Severity.HIGH if blur_ratio > 0.4 else Severity.MEDIUM,
                confidence=blur_ratio,
                evidence={"blur_ratio": blur_ratio, "blur_regions": len(blur_regions)}
            ))
        
        # Check for uniform overlay (paint-over detection)
        overlay_anomaly = self._detect_uniform_overlay(img)
        if overlay_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.OVERLAY_DETECTED,
                description="Region with unusually uniform color detected - possible paint-over to cover original content",
                location=overlay_anomaly.get("location"),
                severity=Severity.HIGH,
                confidence=overlay_anomaly["confidence"],
                evidence={"uniformity": overlay_anomaly["uniformity"]}
            ))
        
        # Check for compression artifacts
        compression_anomaly = self._detect_compression_artifacts(gray)
        if compression_anomaly["is_anomalous"]:
            anomalies.append(Anomaly(
                type=AnomalyType.COMPRESSION_ARTIFACT,
                description="Inconsistent compression artifacts detected - possible document manipulation or different compression applied to different regions",
                location=compression_anomaly.get("location"),
                severity=Severity.MEDIUM,
                confidence=compression_anomaly["confidence"],
                evidence={"artifact_regions": compression_anomaly["regions"]}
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
    
    async def generate_report(
        self,
        image_path: str,
        document_type: str,
        ocr_result: any = None,
        layout_result: any = None,
        template_features: Dict = None
    ) -> ForensicReport:
        """Generate complete forensic report"""
        
        logger.info("forensic_analysis_started", image_path=image_path, doc_type=document_type)
        
        all_anomalies = []
        
        # Run all detectors in parallel (conceptually)
        
        # 1. Text tampering detection
        if ocr_result and ocr_result.words:
            text_anomalies = self.text_detector.analyze(
                image_path, 
                ocr_result.words,
                template_features.get("text") if template_features else None
            )
            all_anomalies.extend(text_anomalies)
        
        # 2. Logo mismatch detection
        logo_bbox = None
        if layout_result and layout_result.logo_regions:
            logo_bbox = layout_result.logo_regions[0]
        
        logo_anomalies = self.logo_detector.analyze(
            image_path,
            logo_bbox,
            template_features.get("logo") if template_features else None
        )
        all_anomalies.extend(logo_anomalies)
        
        # 3. Photo tampering detection
        photo_bbox = None
        if layout_result and hasattr(layout_result, 'photo_region'):
            photo_bbox = layout_result.photo_region
        
        photo_anomalies = self.photo_detector.analyze(
            image_path,
            photo_bbox,
            template_features.get("photo") if template_features else None
        )
        all_anomalies.extend(photo_anomalies)
        
        # 4. Edge tampering detection
        edge_anomalies = self.edge_detector.analyze(image_path)
        all_anomalies.extend(edge_anomalies)
        
        # 5. Blur and overlay detection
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
        
        # High severity issues first
        high_issues = [a for a in anomalies if a.severity == Severity.HIGH]
        if high_issues:
            issue_types = list(set(a.type.value.replace("_", " ").title() for a in high_issues))
            summary_parts.append(f"CRITICAL: {', '.join(issue_types)}")
        
        # Medium severity
        medium_issues = [a for a in anomalies if a.severity == Severity.MEDIUM]
        if medium_issues:
            issue_types = list(set(a.type.value.replace("_", " ").title() for a in medium_issues))
            summary_parts.append(f"WARNING: {', '.join(issue_types)}")
        
        if decision == "REJECTED":
            return f"Document REJECTED. Issues found: {'; '.join(summary_parts)}"
        elif decision == "NEEDS_REVIEW":
            return f"Document requires manual review. {'; '.join(summary_parts)}"
        else:
            return f"Document APPROVED with minor notes. {'; '.join(summary_parts)}" if summary_parts else "Document appears authentic."
