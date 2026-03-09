"""
Bayesian Document Structure Recognition Service

Based on "Text Visualization with Bayesian MultEG" paper concepts:
- Recursive language model for text-to-region mapping
- Variational inference for structure recognition  
- Mutual exclusivity for anomaly detection

The model learns to map document text to visual regions hierarchically,
enabling better template matching and forgery detection.
"""

import numpy as np
from typing import Optional, list
from dataclasses import dataclass
from src.common.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Region:
    """Document region (header, body, logo, watermark, etc.)"""
    region_type: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    text_content: str = ""
    children: list = None
    
    def __post_init__(self):
        if self.children is None:
            self.children = []


@dataclass 
class StructureResult:
    """Result of Bayesian structure recognition"""
    regions: list[Region]
    hierarchical_tree: Region
    anomaly_score: float
    template_confidence: float
    latent_variables: dict


class VariationalRecognitionModel:
    """
    Recognition model q(z|x) - approximates posterior over latent structure
    Based on variational inference from the paper
    """
    
    def __init__(self, latent_dim: int = 64):
        self.latent_dim = latent_dim
        self.region_embeddings = {}
        self._initialize_region_types()
    
    def _initialize_region_types(self):
        """Initialize region type embeddings for Indian documents"""
        self.region_types = {
            "header": {"typical_height_ratio": 0.1, "typical_width_ratio": 1.0},
            "logo": {"typical_height_ratio": 0.1, "typical_width_ratio": 0.15},
            "title": {"typical_height_ratio": 0.05, "typical_width_ratio": 0.8},
            "photo": {"typical_height_ratio": 0.25, "typical_width_ratio": 0.25},
            "text_block": {"typical_height_ratio": 0.15, "typical_width_ratio": 0.7},
            "watermark": {"typical_height_ratio": 0.3, "typical_width_ratio": 0.6},
            "footer": {"typical_height_ratio": 0.08, "typical_width_ratio": 1.0},
            "qr_code": {"typical_height_ratio": 0.12, "typical_width_ratio": 0.12},
            "signature": {"typical_height_ratio": 0.08, "typical_width_ratio": 0.3},
        }
    
    def recognize(
        self, 
        ocr_words: list, 
        image_width: int, 
        image_height: int
    ) -> tuple[list[Region], dict]:
        """
        Recognize document structure using variational inference
        
        Args:
            ocr_words: List of OCR word results with bbox and text
            image_width: Image width
            image_height: Image height
            
        Returns:
            Recognized regions and latent variables
        """
        regions = []
        latent_vars = {"region_probs": {}, "hierarchical_depth": 0}
        
        word_positions = [(w.bbox.x, w.bbox.y, w.bbox.width, w.bbox.height, w.text) 
                        for w in ocr_words]
        
        if not word_positions:
            return regions, latent_vars
        
        y_coords = [w[1] for w in word_positions]
        lines = self._group_into_lines(y_coords, word_positions)
        
        for line_idx, line in enumerate(lines):
            line_height = np.mean([h for _, _, _, h, _ in line])
            line_y = np.mean([y for y, _, _, _, _ in line])
            
            region_type = self._infer_region_type(
                line, line_idx, len(lines), 
                image_height, image_width
            )
            
            x_min = min(x for x, _, _, _, _ in line)
            x_max = max(x + w for x, _, w, _, _ in line)
            
            confidence = self._calculate_region_confidence(
                region_type, line_height / image_height, line
            )
            
            region_text = " ".join([t for _, _, _, _, t in line])
            
            region = Region(
                region_type=region_type,
                x=x_min,
                y=int(line_y - line_height/2),
                width=x_max - x_min,
                height=int(line_height),
                confidence=confidence,
                text_content=region_text
            )
            
            regions.append(region)
            latent_vars["region_probs"][region_type] = (
                latent_vars["region_probs"].get(region_type, 0) + 1
            )
        
        latent_vars["hierarchical_depth"] = self._calculate_depth(regions)
        
        return regions, latent_vars
    
    def _group_into_lines(
        self, 
        y_coords: list, 
        words: list
    ) -> list[list]:
        """Group words into lines based on y-coordinates"""
        if not words:
            return []
        
        y_sorted = sorted(zip(y_coords, words), key=lambda x: x[0])
        lines = []
        current_line = [y_sorted[0][1]]
        current_y = y_sorted[0][0]
        
        for y, word in y_sorted[1:]:
            if abs(y - current_y) < 15:
                current_line.append(word)
            else:
                lines.append(current_line)
                current_line = [word]
                current_y = y
        
        if current_line:
            lines.append(current_line)
        
        return lines
    
    def _infer_region_type(
        self, 
        line: list, 
        line_idx: int, 
        total_lines: int,
        img_height: int,
        img_width: int
    ) -> str:
        """Infer region type using heuristics (simplified inference)"""
        if line_idx == 0:
            return "header"
        
        ratio = line_idx / max(total_lines, 1)
        
        if ratio < 0.15:
            return "logo" if self._has_logo_indicators(line) else "header"
        elif ratio < 0.25:
            return "title"
        elif ratio > 0.85:
            return "footer"
        elif self._has_qr_indicators(line):
            return "qr_code"
        elif self._has_signature_indicators(line):
            return "signature"
        else:
            return "text_block"
    
    def _has_logo_indicators(self, line: list) -> bool:
        """Check if line contains logo indicators"""
        text = " ".join([w[4].lower() for w in line])
        logo_keywords = ["uidai", "income tax", "govt", "india", "department"]
        return any(kw in text for kw in logo_keywords)
    
    def _has_qr_indicators(self, line: list) -> bool:
        """Check for QR code indicators"""
        text = " ".join([w[4].lower() for w in line])
        return len(text) < 20 and any(c.isdigit() for c in text)
    
    def _has_signature_indicators(self, line: list) -> bool:
        """Check for signature area"""
        return False
    
    def _calculate_region_confidence(
        self, 
        region_type: str, 
        height_ratio: float,
        line: list
    ) -> float:
        """Calculate confidence for region type"""
        if region_type not in self.region_types:
            return 0.5
        
        expected_ratio = self.region_types[region_type]["typical_height_ratio"]
        ratio_diff = abs(height_ratio - expected_ratio)
        
        confidence = max(0.3, 1.0 - ratio_diff * 5)
        
        return min(confidence, 1.0)
    
    def _calculate_depth(self, regions: list[Region]) -> int:
        """Calculate hierarchical depth of document structure"""
        unique_types = set(r.region_type for r in regions)
        return len(unique_types)


class RecursiveGenerativeModel:
    """
    Generative model p(x|z) - generates visual from latent structure
    Implements recursive text-to-region mapping from the paper
    """
    
    def __init__(self):
        self.recognition_model = VariationalRecognitionModel()
        self.document_templates = {}
        self._initialize_templates()
    
    def _initialize_templates(self):
        """Initialize document templates for Indian IDs"""
        self.document_templates = {
            "pan_card": {
                "expected_regions": ["header", "logo", "title", "text_block", "signature"],
                "region_order": ["header", "logo", "title", "text_block", "text_block", "signature"],
                "required_regions": ["logo", "title"],
            },
            "aadhar_card": {
                "expected_regions": ["header", "logo", "title", "photo", "text_block", "qr_code"],
                "region_order": ["header", "logo", "title", "photo", "text_block", "qr_code"],
                "required_regions": ["logo", "qr_code", "photo"],
            },
            "passport": {
                "expected_regions": ["header", "logo", "title", "photo", "text_block", "footer"],
                "region_order": ["header", "logo", "title", "photo", "text_block", "footer"],
                "required_regions": ["logo", "photo"],
            }
        }
    
    def generate(
        self, 
        document_type: str,
        image_width: int,
        image_height: int
    ) -> list[Region]:
        """Generate expected structure for a document type"""
        if document_type not in self.document_templates:
            return []
        
        template = self.document_templates[document_type]
        regions = []
        
        for idx, region_type in enumerate(template["region_order"]):
            y_ratio = (idx + 1) / (len(template["region_order"]) + 1)
            
            region_info = self.recognition_model.region_types.get(
                region_type, 
                {"typical_height_ratio": 0.1, "typical_width_ratio": 0.7}
            )
            
            region = Region(
                region_type=region_type,
                x=int(image_width * 0.1),
                y=int(image_height * y_ratio),
                width=int(image_width * region_info["typical_width_ratio"]),
                height=int(image_height * region_info["typical_height_ratio"]),
                confidence=0.8
            )
            regions.append(region)
        
        return regions
    
    def recursive_match(
        self,
        detected_regions: list[Region],
        expected_regions: list[Region]
    ) -> float:
        """
        Recursive matching between detected and expected regions
        Uses mutual exclusivity principle
        """
        if not expected_regions or not detected_regions:
            return 0.0
        
        match_score = 0.0
        matched_indices = set()
        
        for exp_region in expected_regions:
            best_match_idx = -1
            best_iou = 0.0
            
            for det_idx, det_region in enumerate(detected_regions):
                if det_idx in matched_indices:
                    continue
                if det_region.region_type != exp_region.region_type:
                    continue
                    
                iou = self._calculate_iou(det_region, exp_region)
                
                if iou > best_iou:
                    best_iou = iou
                    best_match_idx = det_idx
            
            if best_match_idx >= 0 and best_iou > 0.3:
                matched_indices.add(best_match_idx)
                match_score += best_iou
        
        return match_score / len(expected_regions) if expected_regions else 0.0
    
    def _calculate_iou(self, region1: Region, region2: Region) -> float:
        """Calculate Intersection over Union"""
        x1 = max(region1.x, region2.x)
        y1 = max(region1.y, region2.y)
        x2 = min(region1.x + region1.width, region2.x + region2.width)
        y2 = min(region1.y + region1.height, region2.y + region2.height)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = region1.width * region1.height
        area2 = region2.width * region2.height
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0


class MutualExclusivityDetector:
    """
    Anomaly detection using Mutual Exclusivity principle
    From the paper: "objects are mutually exclusive - one location = one object"
    """
    
    def __init__(self):
        self.baseline_statistics = {}
    
    def detect_anomalies(
        self,
        detected_regions: list[Region],
        expected_regions: list[Region]
    ) -> float:
        """
        Detect anomalies using mutual exclusivity
        High score = more anomalies = potential forgery
        """
        if not detected_regions:
            return 1.0
        
        anomaly_score = 0.0
        
        region_type_counts = {}
        for region in detected_regions:
            region_type_counts[region.region_type] = (
                region_type_counts.get(region.region_type, 0) + 1
            )
        
        for rtype, count in region_type_counts.items():
            if rtype in ["logo", "qr_code", "photo"]:
                if count > 2:
                    anomaly_score += 0.3 * (count - 2)
        
        unexpected_types = set(r.region_type for r in detected_regions)
        expected_types = set(r.region_type for r in expected_regions)
        unexpected = unexpected_types - expected_types
        
        anomaly_score += 0.2 * len(unexpected)
        
        overlap_anomalies = self._check_overlaps(detected_regions)
        anomaly_score += overlap_anomalies
        
        return min(anomaly_score, 1.0)
    
    def _check_overlaps(self, regions: list[Region]) -> float:
        """Check for overlapping regions (violates mutual exclusivity)"""
        overlap_count = 0
        total_pairs = 0
        
        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                total_pairs += 1
                if self._regions_overlap(regions[i], regions[j]):
                    overlap_count += 1
        
        return overlap_count / max(total_pairs, 1)
    
    def _regions_overlap(self, r1: Region, r2: Region) -> bool:
        """Check if two regions overlap"""
        return not (r1.x + r1.width < r2.x or 
                   r2.x + r2.width < r1.x or
                   r1.y + r1.height < r2.y or
                   r2.y + r2.height < r1.y)


class BayesianStructureService:
    """
    Main service integrating all components from the paper
    """
    
    def __init__(self):
        self.generative_model = RecursiveGenerativeModel()
        self.anomaly_detector = MutualExclusivityDetector()
    
    async def analyze_structure(
        self,
        ocr_words: list,
        image_width: int,
        image_height: int,
        document_type: str
    ) -> StructureResult:
        """
        Main entry point for Bayesian structure analysis
        """
        logger.info("bayesian_structure_analysis_started", 
                   doc_type=document_type,
                   word_count=len(ocr_words))
        
        recognition = VariationalRecognitionModel()
        detected_regions, latent_vars = recognition.recognize(
            ocr_words, image_width, image_height
        )
        
        expected_regions = self.generative_model.generate(
            document_type, image_width, image_height
        )
        
        template_confidence = self.generative_model.recursive_match(
            detected_regions, expected_regions
        )
        
        anomaly_score = self.anomaly_detector.detect_anomalies(
            detected_regions, expected_regions
        )
        
        hierarchical_tree = self._build_hierarchy(detected_regions)
        
        logger.info(
            "bayesian_structure_complete",
            detected_regions=len(detected_regions),
            expected_regions=len(expected_regions),
            anomaly_score=anomaly_score,
            template_confidence=template_confidence
        )
        
        return StructureResult(
            regions=detected_regions,
            hierarchical_tree=hierarchical_tree,
            anomaly_score=anomaly_score,
            template_confidence=template_confidence,
            latent_variables=latent_vars
        )
    
    def _build_hierarchy(self, regions: list[Region]) -> Region:
        """Build hierarchical tree structure"""
        if not regions:
            return None
        
        root = Region(
            region_type="document",
            x=0, y=0, width=0, height=0,
            confidence=1.0
        )
        
        type_groups = {}
        for region in regions:
            if region.region_type not in type_groups:
                type_groups[region.region_type] = []
            type_groups[region.region_type].append(region)
        
        for rtype, region_list in type_groups.items():
            parent = Region(
                region_type=rtype,
                x=min(r.x for r in region_list),
                y=min(r.y for r in region_list),
                width=max(r.x + r.width for r in region_list) - min(r.x for r in region_list),
                height=max(r.y + r.height for r in region_list) - min(r.y for r in region_list),
                confidence=np.mean([r.confidence for r in region_list])
            )
            parent.children = region_list
            root.children.append(parent)
        
        return root
