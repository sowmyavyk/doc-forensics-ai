"""
Template-based Document Analysis Service

Allows users to upload up to 2 template images, trains on them,
and uses the trained model to detect document types and analyze forgeries.
"""

import cv2
import numpy as np
import hashlib
from pathlib import Path
from typing import Optional, List, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import json

from src.common.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TemplateFeatures:
    """Features extracted from a template image"""
    document_type: str
    image_hash: str
    text_regions: list
    logo_position: Optional[Tuple[int, int, int, int]]
    watermark_position: Optional[Tuple[int, int, int, int]]
    color_histogram: np.ndarray
    edge_density: float
    structure_hierarchy: dict
    image_size: Tuple[int, int]


@dataclass
class TrainedTemplate:
    """A trained template with extracted features"""
    document_type: str
    features: TemplateFeatures
    sample_count: int = 1
    features_list: list = field(default_factory=list)
    
    def add_sample(self, features: TemplateFeatures):
        self.features_list.append(features)
        self.sample_count += 1
        self._aggregate_features()
    
    def _aggregate_features(self):
        """Aggregate features from multiple samples"""
        if not self.features_list:
            return
        
        self.features.text_regions = self._aggregate_regions()
        self.features.logo_position = self._aggregate_position('logo')
        self.features.watermark_position = self._aggregate_position('watermark')
        
        histograms = [f.color_histogram for f in self.features_list]
        self.features.color_histogram = np.mean(histograms, axis=0)
        
        edge_densities = [f.edge_density for f in self.features_list]
        self.features.edge_density = np.mean(edge_densities)
    
    def _aggregate_regions(self) -> list:
        if not self.features_list:
            return []
        
        all_regions = []
        for f in self.features_list:
            all_regions.extend(f.text_regions)
        return all_regions
    
    def _aggregate_position(self, pos_type: str) -> Optional[Tuple[int, int, int, int]]:
        positions = []
        for f in self.features_list:
            if pos_type == 'logo' and f.logo_position:
                positions.append(f.logo_position)
            elif pos_type == 'watermark' and f.watermark_position:
                positions.append(f.watermark_position)
        
        if not positions:
            return None
        
        avg_x = int(np.mean([p[0] for p in positions]))
        avg_y = int(np.mean([p[1] for p in positions]))
        avg_w = int(np.mean([p[2] for p in positions]))
        avg_h = int(np.mean([p[3] for p in positions]))
        
        return (avg_x, avg_y, avg_w, avg_h)


class TemplateTrainer:
    """Train on uploaded template images"""
    
    def __init__(self, storage_path: str = "./data/templates"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.templates: dict[str, TrainedTemplate] = {}
    
    def _extract_features(self, image_path: str, document_type: str) -> TemplateFeatures:
        """Extract features from an image"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        with open(image_path, 'rb') as f:
            image_hash = hashlib.md5(f.read()).hexdigest()
        
        text_regions = self._detect_text_regions(img)
        logo_pos = self._detect_logo_position(img)
        watermark_pos = self._detect_watermark_position(img)
        
        color_hist = self._compute_color_histogram(img)
        edge_density = self._compute_edge_density(gray)
        
        structure = self._extract_structure(text_regions, h, w)
        
        return TemplateFeatures(
            document_type=document_type,
            image_hash=image_hash,
            text_regions=text_regions,
            logo_position=logo_pos,
            watermark_position=watermark_pos,
            color_histogram=color_hist,
            edge_density=edge_density,
            structure_hierarchy=structure,
            image_size=(w, h)
        )
    
    def _detect_text_regions(self, img: np.ndarray) -> list:
        """Detect text regions in image"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        thresh = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        img_h, img_w = img.shape[:2]
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 200 and area < (img_h * img_w * 0.4):
                x, y, cw, ch = cv2.boundingRect(cnt)
                aspect_ratio = cw / (ch + 1e-6)
                if 0.5 < aspect_ratio < 50 and ch > 5:
                    regions.append({
                        "bbox": (x, y, cw, ch),
                        "area": area,
                        "aspect_ratio": aspect_ratio,
                        "y_position": y / img_h
                    })
        
        return regions
    
    def _detect_logo_position(self, img: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect logo position (typically top-left or top-right)"""
        h, w = img.shape[:2]
        
        regions = [
            (0, 0, int(w*0.15), int(h*0.15)),
            (int(w*0.85), 0, int(w*0.15), int(h*0.15)),
        ]
        
        for x, y, rw, rh in regions:
            roi = img[y:y+rh, x:x+rw]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            
            if edge_density > 0.08:
                return (x, y, rw, rh)
        
        return None
    
    def _detect_watermark_position(self, img: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect watermark position (typically center)"""
        h, w = img.shape[:2]
        
        x = int(w * 0.2)
        y = int(h * 0.3)
        rw = int(w * 0.6)
        rh = int(h * 0.4)
        
        roi = img[y:y+rh, x:x+rw]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        white_ratio = np.sum(thresh > 128) / thresh.size
        
        if 0.3 < white_ratio < 0.8:
            return (x, y, rw, rh)
        
        return None
    
    def _compute_color_histogram(self, img: np.ndarray) -> np.ndarray:
        """Compute color histogram"""
        hist_b = cv2.calcHist([img], [0], None, [32], [0, 256])
        hist_g = cv2.calcHist([img], [1], None, [32], [0, 256])
        hist_r = cv2.calcHist([img], [2], None, [32], [0, 256])
        
        hist = np.concatenate([hist_b, hist_g, hist_r]).flatten()
        hist = hist / (hist.sum() + 1e-6)
        
        return hist
    
    def _compute_edge_density(self, gray: np.ndarray) -> float:
        """Compute edge density"""
        edges = cv2.Canny(gray, 50, 150)
        return np.sum(edges > 0) / edges.size
    
    def _extract_structure(self, text_regions: list, img_h: int, img_w: int) -> dict:
        """Extract hierarchical structure"""
        if not text_regions:
            return {"levels": [], "region_count": 0}
        
        y_positions = [r["y_position"] for r in text_regions]
        
        levels = []
        for i in range(3):
            y_threshold = (i + 1) / 4
            count = sum(1 for y in y_positions if y < y_threshold)
            if i > 0:
                count -= sum(1 for y in y_positions if y < i / 4)
            levels.append(count)
        
        return {
            "levels": levels,
            "region_count": len(text_regions),
            "avg_aspect_ratio": np.mean([r["aspect_ratio"] for r in text_regions]) if text_regions else 0
        }
    
    async def train_on_template(
        self, 
        image_path: str, 
        document_type: str
    ) -> TrainedTemplate:
        """Train on a template image"""
        logger.info("training_on_template", document_type=document_type, image=image_path)
        
        features = self._extract_features(image_path, document_type)
        
        if document_type in self.templates:
            self.templates[document_type].add_sample(features)
            template = self.templates[document_type]
        else:
            template = TrainedTemplate(
                document_type=document_type,
                features=features,
                sample_count=1,
                features_list=[features]
            )
            self.templates[document_type] = template
        
        logger.info("template_trained", document_type=document_type, samples=template.sample_count)
        
        return template
    
    def get_trained_templates(self) -> dict:
        """Get all trained templates"""
        return {k: v.sample_count for k, v in self.templates.items()}
    
    def save_templates(self, path: str = None):
        """Save templates to disk"""
        save_path = path or str(self.storage_path / "templates.json")
        
        data = {}
        for doc_type, template in self.templates.items():
            data[doc_type] = {
                "document_type": doc_type,
                "sample_count": template.sample_count,
                "features": {
                    "image_hash": template.features.image_hash,
                    "image_size": template.features.image_size,
                    "edge_density": float(template.features.edge_density),
                    "structure": template.features.structure_hierarchy,
                }
            }
        
        with open(save_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info("templates_saved", path=save_path)
    
    def load_templates(self, path: str = None):
        """Load templates from disk"""
        load_path = path or str(self.storage_path / "templates.json")
        
        if not Path(load_path).exists():
            logger.warning("templates_file_not_found", path=load_path)
            return
        
        with open(load_path, 'r') as f:
            data = json.load(f)
        
        for doc_type, template_data in data.items():
            try:
                # Reconstruct TrainedTemplate from saved data
                features_data = template_data.get("features", {})
                
                # Recreate TemplateFeatures
                features = TemplateFeatures(
                    document_type=features_data.get("document_type", doc_type),
                    image_hash=features_data.get("image_hash", ""),
                    text_regions=features_data.get("text_regions", []),
                    logo_position=tuple(features_data.get("logo_position")) if features_data.get("logo_position") else None,
                    watermark_position=tuple(features_data.get("watermark_position")) if features_data.get("watermark_position") else None,
                    color_histogram=np.array(features_data.get("color_histogram", [])),
                    edge_density=float(features_data.get("edge_density", 0)),
                    structure_hierarchy=features_data.get("structure_hierarchy", {}),
                    image_size=tuple(features_data.get("image_size", [0, 0])),
                )
                
                # Create TrainedTemplate
                template = TrainedTemplate(
                    document_type=doc_type,
                    features=features,
                    sample_count=template_data.get("sample_count", 1),
                )
                
                self.templates[doc_type] = template
                logger.info("template_loaded", document_type=doc_type, sample_count=template.sample_count)
            except Exception as e:
                logger.error("template_load_failed", document_type=doc_type, error=str(e))


class DocumentTypeClassifier:
    """Classify document type based on trained templates"""
    
    def __init__(self, trainer: TemplateTrainer):
        self.trainer = trainer
    
    def classify(self, image_path: str) -> Tuple[str, float, dict]:
        """
        Classify document type by comparing with trained templates
        
        Returns:
            (document_type, confidence, scores)
        """
        try:
            features = self.trainer._extract_features(image_path, "unknown")
        except ValueError as e:
            return "unknown", 0.0, {"error": str(e)}
        
        if not self.trainer.templates:
            return "unknown", 0.0, {"error": "No templates trained"}
        
        scores = {}
        
        for doc_type, template in self.trainer.templates.items():
            score = self._compare_features(features, template.features)
            scores[doc_type] = score
        
        if not scores:
            return "unknown", 0.0, scores
        
        best_type = max(scores, key=scores.get)
        confidence = scores[best_type]
        
        if confidence < 0.3:
            return "unknown", confidence, scores
        
        return best_type, confidence, scores
    
    def _compare_features(self, features: TemplateFeatures, template_features: TemplateFeatures) -> float:
        """Compare features to compute similarity"""
        score = 0.0
        weights = {
            "structure": 0.35,
            "color": 0.25,
            "edge": 0.20,
            "logo": 0.10,
            "watermark": 0.10
        }
        
        struct_score = self._compare_structure(
            features.structure_hierarchy, 
            template_features.structure_hierarchy
        )
        score += weights["structure"] * struct_score
        
        color_score = self._compare_histograms(
            features.color_histogram, 
            template_features.color_histogram
        )
        score += weights["color"] * color_score
        
        edge_score = 1.0 - abs(features.edge_density - template_features.edge_density)
        score += weights["edge"] * edge_score
        
        logo_score = self._compare_positions(
            features.logo_position, 
            template_features.logo_position
        )
        score += weights["logo"] * logo_score
        
        watermark_score = self._compare_positions(
            features.watermark_position, 
            template_features.watermark_position
        )
        score += weights["watermark"] * watermark_score
        
        return score
    
    def _compare_structure(self, s1: dict, s2: dict) -> float:
        """Compare structure hierarchies"""
        if not s1 or not s2:
            return 0.5
        
        region_diff = abs(s1.get("region_count", 0) - s2.get("region_count", 0))
        region_score = max(0, 1.0 - region_diff / 20)
        
        levels1 = s1.get("levels", [])
        levels2 = s2.get("levels", [])
        
        if levels1 and levels2:
            level_diff = sum(abs(a - b) for a, b in zip(levels1, levels2))
            level_score = max(0, 1.0 - level_diff / 10)
        else:
            level_score = 0.5
        
        return (region_score + level_score) / 2
    
    def _compare_histograms(self, h1: np.ndarray, h2: np.ndarray) -> float:
        """Compare color histograms using correlation"""
        if h1 is None or h2 is None:
            return 0.5
        
        h1 = h1.flatten()
        h2 = h2.flatten()
        
        if len(h1) != len(h2):
            return 0.5
        
        correlation = np.corrcoef(h1, h2)[0, 1]
        
        return max(0, (correlation + 1) / 2)
    
    def _compare_positions(self, pos1: Optional, pos2: Optional) -> float:
        """Compare region positions"""
        if pos1 is None and pos2 is None:
            return 1.0
        if pos1 is None or pos2 is None:
            return 0.0
        
        x1, y1, w1, h1 = pos1
        x2, y2, w2, h2 = pos2
        
        x_diff = abs(x1 - x2) / (max(x1, x2) + 1)
        y_diff = abs(y1 - y2) / (max(y1, y2) + 1)
        
        w_diff = abs(w1 - w2) / (max(w1, w2) + 1)
        h_diff = abs(h1 - h2) / (max(h1, h2) + 1)
        
        avg_diff = (x_diff + y_diff + w_diff + h_diff) / 4
        
        return max(0, 1.0 - avg_diff)


class TemplateAnalyzer:
    """Analyze document against trained templates for forgery detection"""
    
    def __init__(self, trainer: TemplateTrainer):
        self.trainer = trainer
        self.classifier = DocumentTypeClassifier(trainer)
    
    async def analyze(
        self, 
        image_path: str, 
        document_type: str = None
    ) -> dict:
        """
        Analyze document for forgery
        
        If document_type provided: analyze against that template
        If not: classify first, then analyze
        """
        if document_type is None:
            doc_type, confidence, scores = self.classifier.classify(image_path)
            
            if doc_type == "unknown" or confidence < 0.3:
                return {
                    "status": "unknown_type",
                    "message": "Document type could not be determined. Please provide document type.",
                    "document_type": None,
                    "confidence": confidence,
                    "all_scores": scores,
                    "requires_user_input": True
                }
            
            document_type = doc_type
        else:
            confidence = 1.0
        
        template = self.trainer.templates.get(document_type)
        if not template:
            return {
                "status": "no_template",
                "message": f"No template found for {document_type}. Please upload template first.",
                "requires_user_input": False
            }
        
        try:
            test_features = self.trainer._extract_features(image_path, document_type)
        except ValueError as e:
            return {"status": "error", "message": str(e)}
        
        similarity = self._compute_similarity(test_features, template.features)
        
        forgery_indicators = self._detect_forgery(test_features, template.features)
        
        is_forged = similarity < 0.6 or len(forgery_indicators) > 2
        
        return {
            "status": "analyzed",
            "document_type": document_type,
            "template_confidence": confidence,
            "similarity_score": similarity,
            "is_forged": is_forged,
            "forgery_indicators": forgery_indicators,
            "requires_user_input": False
        }
    
    def _compute_similarity(
        self, 
        test_features: TemplateFeatures, 
        template_features: TemplateFeatures
    ) -> float:
        """Compute overall similarity score"""
        classifier = DocumentTypeClassifier(self.trainer)
        return classifier._compare_features(test_features, template_features)
    
    def _detect_forgery(
        self, 
        test_features: TemplateFeatures, 
        template_features: TemplateFeatures
    ) -> list:
        """Detect forgery indicators"""
        indicators = []
        
        if test_features.logo_position and template_features.logo_position:
            logo_sim = self._position_similarity(
                test_features.logo_position, 
                template_features.logo_position
            )
            if logo_sim < 0.5:
                indicators.append("Logo position mismatch")
        
        if test_features.watermark_position and template_features.watermark_position:
            watermark_sim = self._position_similarity(
                test_features.watermark_position,
                template_features.watermark_position
            )
            if watermark_sim < 0.5:
                indicators.append("Watermark position mismatch")
        
        test_regions = test_features.structure_hierarchy.get("region_count", 0)
        template_regions = template_features.structure_hierarchy.get("region_count", 0)
        
        if template_regions > 0:
            region_ratio = test_regions / template_regions
            if region_ratio < 0.5:
                indicators.append("Too few text regions (possible removal)")
            elif region_ratio > 1.5:
                indicators.append("Too many text regions (possible addition)")
        
        edge_diff = abs(test_features.edge_density - template_features.edge_density)
        if edge_diff > 0.1:
            indicators.append("Edge pattern differs from template")
        
        return indicators
    
    def _position_similarity(self, pos1, pos2) -> float:
        if pos1 is None or pos2 is None:
            return 0.5
        
        x1, y1, w1, h1 = pos1
        x2, y2, w2, h2 = pos2
        
        x_sim = 1.0 - min(abs(x1 - x2) / max(x1, x2, 1), 1.0)
        y_sim = 1.0 - min(abs(y1 - y2) / max(y1, y2, 1), 1.0)
        
        return (x_sim + y_sim) / 2
