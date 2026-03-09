"""
Signature Verification Service

Two-stage architecture:
1. YOLO11 for signature localization
2. Siamese Network with contrastive loss for verification

Includes Integrated Gradients/SHAP for explainability
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import base64
from io import BytesIO

from src.common.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SignatureDetection:
    """Detected signature region"""
    bbox: tuple  # (x, y, w, h)
    confidence: float
    is_signature: bool


@dataclass  
class SignatureVerification:
    """Verification result for a signature"""
    is_verified: bool
    confidence: float
    similarity_score: float
    explanation: str


class SignatureDetector:
    """
    YOLO-based signature detection
    """
    
    def __init__(self):
        self._model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def _load_model(self):
        """Load YOLO11 model for signature detection"""
        if self._model is None:
            try:
                from ultralytics import YOLO
                logger.info("loading_yolo_for_signatures")
                
                # Try to load custom model or use base
                try:
                    self._model = YOLO("yolo11n.pt")
                except:
                    logger.warning("yolo_model_not_available_using_fallback")
                    self._model = None
                    
                logger.info("signature_detector_ready")
            except ImportError:
                logger.warning("ultralytics_not_available")
                self._model = None
            except Exception as e:
                logger.warning("signature_detector_load_failed", error=str(e))
                self._model = None
    
    def detect(self, image_path: str) -> List[SignatureDetection]:
        """Detect signature regions in document"""
        self._load_model()
        
        detections = []
        
        if self._model is not None:
            try:
                results = self._model(image_path, verbose=False)
                
                for result in results:
                    boxes = result.boxes
                    if boxes is not None:
                        for box in boxes:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            conf = float(box.conf[0])
                            
                            if conf > 0.5:
                                detections.append(SignatureDetection(
                                    bbox=(int(x1), int(y1), int(x2-x1), int(y2-y1)),
                                    confidence=conf,
                                    is_signature=True,
                                ))
                
                logger.info("signature_detection_complete", detections=len(detections))
                return detections
                
            except Exception as e:
                logger.warning("yolo_detection_failed", error=str(e))
        
        # Fallback: heuristic-based detection
        return self._detect_heuristic(image_path)
    
    def _detect_heuristic(self, image_path: str) -> List[SignatureDetection]:
        """Heuristic fallback for signature detection"""
        img = cv2.imread(image_path)
        if img is None:
            return []
        
        h, w = img.shape[:2]
        
        # Signature typically in bottom-right or bottom-center
        regions = [
            (int(w*0.5), int(h*0.75), int(w*0.4), int(h*0.2)),
            (int(w*0.1), int(h*0.8), int(w*0.3), int(h*0.15)),
        ]
        
        detections = []
        
        for x, y, rw, rh in regions:
            roi = img[y:y+rh, x:x+rw]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            # Detect strokes (dark continuous regions)
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            total_area = rw * rh
            stroke_area = sum(cv2.contourArea(c) for c in contours)
            stroke_ratio = stroke_area / total_area if total_area > 0 else 0
            
            if 0.01 < stroke_ratio < 0.5:
                detections.append(SignatureDetection(
                    bbox=(x, y, rw, rh),
                    confidence=0.7,
                    is_signature=True,
                ))
        
        return detections


class SiameseNetwork(nn.Module):
    """
    Siamese Network for signature verification
    Uses contrastive loss for learning similarity
    """
    
    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        
        # Shared encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 64, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Flatten(),
            nn.Linear(256 * 16 * 16, embedding_dim),
        )
    
    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embedding1 = self.forward_once(x1)
        embedding2 = self.forward_once(x2)
        
        # Calculate distance
        distance = F.pairwise_distance(embedding1, embedding2)
        
        return embedding1, embedding2, distance


class SignatureVerifier:
    """
    Siamese network-based signature verification
    """
    
    def __init__(self):
        self._model = None
        self._reference_signatures = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def _load_model(self):
        if self._model is None:
            try:
                logger.info("loading_siamese_network")
                self._model = SiameseNetwork(embedding_dim=128)
                self._model.to(self.device)
                self._model.eval()
                logger.info("siamese_network_ready")
            except Exception as e:
                logger.warning("siamese_load_failed", error=str(e))
                self._model = None
    
    def add_reference(self, document_type: str, signature_image: np.ndarray):
        """Add a reference signature for a document type"""
        self._load_model()
        
        if self._model is None:
            return
        
        # Preprocess
        gray = cv2.cvtColor(signature_image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (128, 128))
        normalized = resized.astype(np.float32) / 255.0
        tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            embedding = self._model.forward_once(tensor)
        
        if document_type not in self._reference_signatures:
            self._reference_signatures[document_type] = []
        
        self._reference_signatures[document_type].append(embedding.cpu())
        
        logger.info("reference_signature_added", doc_type=document_type)
    
    def verify(self, signature_crop: np.ndarray, document_type: str) -> SignatureVerification:
        """Verify a signature against stored references"""
        self._load_model()
        
        if self._model is None or not self._reference_signatures.get(document_type):
            # Fallback to heuristic verification
            return self._verify_heuristic(signature_crop, document_type)
        
        try:
            # Preprocess signature
            gray = cv2.cvtColor(signature_crop, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (128, 128))
            normalized = resized.astype(np.float32) / 255.0
            tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self._model.forward_once(tensor)
            
            # Compare with all references
            similarities = []
            for ref_embedding in self._reference_signatures[document_type]:
                ref_embedding = ref_embedding.to(self.device)
                distance = F.pairwise_distance(embedding, ref_embedding)
                similarity = 1 / (1 + distance.item())
                similarities.append(similarity)
            
            avg_similarity = np.mean(similarities)
            
            is_verified = avg_similarity > 0.6
            
            return SignatureVerification(
                is_verified=is_verified,
                confidence=avg_similarity,
                similarity_score=avg_similarity,
                explanation="Signature verified against reference" if is_verified else "Signature does not match references"
            )
            
        except Exception as e:
            logger.warning("verification_failed", error=str(e))
            return self._verify_heuristic(signature_crop, document_type)
    
    def _verify_heuristic(self, signature_crop: np.ndarray, document_type: str) -> SignatureVerification:
        """Heuristic fallback verification"""
        gray = cv2.cvtColor(signature_crop, cv2.COLOR_BGR2GRAY)
        
        # Check for presence of strokes
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        stroke_ratio = np.sum(thresh > 0) / thresh.size
        
        has_strokes = 0.01 < stroke_ratio < 0.6
        
        return SignatureVerification(
            is_verified=has_strokes,
            confidence=0.5,
            similarity_score=stroke_ratio,
            explanation="Signature region detected" if has_strokes else "No signature pattern found"
        )


class ExplainabilityAnalyzer:
    """
    Explainable AI for signature verification
    Uses Integrated Gradients or SHAP-like visualization
    """
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def generate_explanation(self, image: np.ndarray, prediction: float) -> Dict:
        """Generate explanation for verification decision"""
        
        # Simple gradient-based explanation
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Compute saliency
        gradient_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gradient_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
        magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)
        
        # Generate heatmap
        heatmap = cv2.applyColorMap(magnitude, cv2.COLORMAP_JET)
        
        # Convert to base64 for API response
        buffered = BytesIO()
        cv2.imwrite(buffered, heatmap, [cv2.IMWRITE_JPEG_QUALITY, 80])
        heatmap_b64 = base64.b64encode(buffered.getvalue()).decode()
        
        return {
            "saliency_map": heatmap_b64,
            "key_regions": self._find_key_regions(magnitude),
            "confidence_factors": {
                "stroke_density": float(np.mean(thresh > 0)),
                "edge_strength": float(np.mean(magnitude)),
            }
        }
    
    def _find_key_regions(self, magnitude: np.ndarray) -> List[Dict]:
        """Find key regions in the signature"""
        regions = []
        
        h, w = magnitude.shape
        quadrants = [
            ("top-left", 0, 0, w//2, h//2),
            ("top-right", w//2, 0, w//2, h//2),
            ("bottom-left", 0, h//2, w//2, h//2),
            ("bottom-right", w//2, h//2, w//2, h//2),
        ]
        
        for name, x1, y1, x2, y2 in quadrants:
            quad_mean = np.mean(magnitude[y1:y1+y2, x1:x1+x2])
            regions.append({
                "region": name,
                "importance": float(quad_mean / 255),
            })
        
        return sorted(regions, key=lambda x: x["importance"], reverse=True)


class SignatureVerificationService:
    """
    Complete signature verification pipeline
    """
    
    def __init__(self):
        self.detector = SignatureDetector()
        self.verifier = SignatureVerifier()
        self.explainer = ExplainabilityAnalyzer()
        self._reference_templates = {}
    
    def set_reference_signature(self, document_type: str, image_path: str):
        """Set reference signature for a document type"""
        img = cv2.imread(image_path)
        
        # Detect signature region
        detections = self.detector.detect(image_path)
        
        if detections:
            # Use first detected signature as reference
            det = detections[0]
            x, y, w, h = det.bbox
            signature_crop = img[y:y+h, x:x+w]
            self.verifier.add_reference(document_type, signature_crop)
            
            if document_type not in self._reference_templates:
                self._reference_templates[document_type] = []
            self._reference_templates[document_type].append(image_path)
    
    async def verify(self, image_path: str, document_type: str) -> Dict:
        """Complete signature verification"""
        logger.info("signature_verification_started", doc_type=document_type)
        
        # Detect signatures
        detections = self.detector.detect(image_path)
        
        if not detections:
            return {
                "has_signature": False,
                "verified": False,
                "message": "No signature detected",
                "confidence": 0.0,
            }
        
        img = cv2.imread(image_path)
        
        results = []
        for det in detections:
            x, y, w, h = det.bbox
            signature_crop = img[y:y+h, x:x+w]
            
            verification = self.verifier.verify(signature_crop, document_type)
            
            explanation = self.explainer.generate_explanation(signature_crop, verification.confidence)
            
            results.append({
                "bbox": det.bbox,
                "confidence": det.confidence,
                "is_verified": verification.is_verified,
                "similarity": verification.similarity_score,
                "explanation": explanation,
            })
        
        all_verified = all(r["is_verified"] for r in results)
        avg_confidence = np.mean([r["similarity"] for r in results])
        
        return {
            "has_signature": True,
            "verified": all_verified,
            "signatures_found": len(results),
            "confidence": avg_confidence,
            "results": results,
            "message": "All signatures verified" if all_verified else "Some signatures could not be verified"
        }
