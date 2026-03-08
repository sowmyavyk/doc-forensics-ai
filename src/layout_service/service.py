import cv2
import numpy as np
from PIL import Image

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


class LayoutService:
    def __init__(self):
        self.config = get_config().layout_service

    def _detect_text_regions_mser(self, img: np.ndarray) -> list[dict]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        mser = cv2.MSER_create(min_area=30, max_area=3000)
        regions, _ = mser.detectRegions(gray)
        
        h, w = img.shape[:2]
        text_regions = []
        
        for region in regions:
            x, y, cw, ch = cv2.boundingRect(region.reshape(-1, 1, 2))
            
            if cw > 5 and ch > 5 and cw < w * 0.8:
                text_regions.append({
                    "bbox": {"x": x, "y": y, "width": cw, "height": ch},
                    "confidence": 0.7,
                })
        
        text_regions = self._merge_nearby_regions(text_regions, threshold=30)
        
        return text_regions

    def _detect_text_regions_contour(self, img: np.ndarray) -> list[dict]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        thresh = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY_INV, 11, 2)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        h, w = img.shape[:2]
        regions = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 200 and area < (h * w * 0.4):
                x, y, cw, ch = cv2.boundingRect(contour)
                
                aspect_ratio = cw / (ch + 1e-6)
                if 0.5 < aspect_ratio < 50 and ch > 5:
                    regions.append({
                        "bbox": {"x": x, "y": y, "width": cw, "height": ch},
                        "confidence": 0.8,
                    })
        
        return regions

    def _merge_nearby_regions(self, regions: list[dict], threshold: int = 30) -> list[dict]:
        if not regions:
            return []
        
        merged = []
        used = set()
        
        for i, reg in enumerate(regions):
            if i in used:
                continue
            
            r1 = reg["bbox"]
            group = [reg]
            used.add(i)
            
            for j, other in enumerate(regions):
                if j in used:
                    continue
                
                r2 = other["bbox"]
                
                dist = ((r1["x"] - r2["x"])**2 + (r1["y"] - r2["y"])**2) ** 0.5
                
                if dist < threshold:
                    group.append(other)
                    used.add(j)
            
            if len(group) > 1:
                xs = [g["bbox"]["x"] for g in group]
                ys = [g["bbox"]["y"] for g in group]
                ws = [g["bbox"]["width"] for g in group]
                hs = [g["bbox"]["height"] for g in group]
                
                merged.append({
                    "bbox": {
                        "x": min(xs),
                        "y": min(ys),
                        "width": max(x + w for x, w in zip(xs, ws)) - min(xs),
                        "height": max(y + h for y, h in zip(ys, hs)) - min(ys),
                    },
                    "confidence": 0.75,
                })
            else:
                merged.append(reg)
        
        return merged

    def _detect_text_regions(self, img: np.ndarray) -> list[dict]:
        mser_regions = self._detect_text_regions_mser(img)
        contour_regions = self._detect_text_regions_contour(img)
        
        all_regions = mser_regions + contour_regions
        
        unique_regions = []
        for reg in all_regions:
            is_duplicate = False
            for unique in unique_regions:
                r1, r2 = reg["bbox"], unique["bbox"]
                if (abs(r1["x"] - r2["x"]) < 20 and abs(r1["y"] - r2["y"]) < 20):
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_regions.append(reg)
        
        return unique_regions

    def _detect_logos(self, img: np.ndarray) -> list[BoundingBox]:
        h, w = img.shape[:2]
        
        regions_to_check = [
            (0, 0, int(w*0.15), int(h*0.12)),  # Top-left
            (int(w*0.8), 0, int(w*0.2), int(h*0.15)),  # Top-right
        ]
        
        logos = []
        for x, y, rw, rh in regions_to_check:
            if rw > 0 and rh > 0:
                roi = img[y:y+rh, x:x+rw]
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                
                edges = cv2.Canny(gray, 50, 150)
                edge_density = np.sum(edges > 0) / edges.size
                
                if edge_density > 0.08:
                    logos.append(BoundingBox(x=x, y=y, width=rw, height=rh))
        
        return logos

    def _detect_photo(self, img: np.ndarray) -> tuple[int, int, int, int] | None:
        h, w = img.shape[:2]
        
        right_section = img[:, int(w*0.65):]
        gray = cv2.cvtColor(right_section, cv2.COLOR_BGR2GRAY)
        
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        if edge_density > 0.1:
            return (int(w*0.65), int(h*0.15), int(w*0.3), int(h*0.35))
        
        return None

    def _detect_qr_code(self, img: np.ndarray) -> bool:
        h, w = img.shape[:2]
        
        qr_regions = [
            img[0:int(h*0.15), int(w*0.75):],
            img[int(h*0.7):, 0:int(w*0.25)],
        ]
        
        for roi in qr_regions:
            if roi.size == 0:
                continue
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            edges = cv2.Canny(gray, 80, 200)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for cnt in contours:
                approx = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
                if len(approx) == 4:
                    return True
        
        return False

    def _classify_document_type(self, img: np.ndarray, text_regions: list[dict]) -> DocumentType:
        h, w = img.shape[:2]
        text_count = len(text_regions)
        
        logos = self._detect_logos(img)
        photo = self._detect_photo(img)
        has_qr = self._detect_qr_code(img)
        
        has_photo_region = photo is not None
        has_logo = len(logos) > 0
        
        if has_qr:
            return DocumentType.AADHAR_CARD
        
        if has_photo_region and text_count > 10:
            return DocumentType.AADHAR_CARD
        
        if has_logo and text_count > 5:
            return DocumentType.PAN_CARD
        
        if text_count > 20:
            return DocumentType.PASSPORT
        
        return DocumentType.UNKNOWN

    async def process_layout(self, image_path: str) -> LayoutResult:
        logger.info("layout_detection_started", image_path=image_path)
        
        img = cv2.imread(image_path)
        if img is None:
            raise DocumentProcessingError(f"Failed to load image: {image_path}")
        
        text_regions = self._detect_text_regions(img)
        
        logo_regions = self._detect_logos(img)
        
        photo_bbox = self._detect_photo(img)
        
        table_regions = []
        
        document_type = self._classify_document_type(img, text_regions)
        
        text_region_objects = [
            TextRegion(
                bbox=BoundingBox(**r["bbox"]),
                text="",
                confidence=r["confidence"],
                is_handwritten=False,
            )
            for r in text_regions
        ]
        
        result = LayoutResult(
            text_regions=text_region_objects,
            handwritten_regions=[],
            logo_regions=logo_regions,
            table_regions=table_regions,
            document_type=document_type,
        )
        
        logger.info(
            "layout_detection_complete",
            document_type=document_type,
            text_regions=len(text_regions),
            logo_regions=len(logo_regions),
            has_photo=photo_bbox is not None,
        )
        
        return result
