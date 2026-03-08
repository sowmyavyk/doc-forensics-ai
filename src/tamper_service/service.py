import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy import fftpack
from skimage import color, filters
from skimage.feature import local_binary_pattern

from src.common.core.config import get_config
from src.common.core.exceptions import DocumentProcessingError, ModelLoadError
from src.common.core.logging import get_logger
from src.common.models.document import BoundingBox, TamperResult

logger = get_logger(__name__)


class TamperDetectionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        features = self.encoder(x)
        return self.decoder(features)


class TamperService:
    def __init__(self):
        self.config = get_config().tamper_service
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                logger.info("loading_tamper_model")
                self._model = TamperDetectionModel()
                
                model_path = self.config.model_path
                if not model_path or model_path == "./models/tamper_detector.pt":
                    logger.warning("tamper_model_not_found_using_dummy")
                    return
                
                state_dict = torch.load(model_path, map_location="cpu")
                self._model.load_state_dict(state_dict)
                self._model.eval()
                logger.info("tamper_model_loaded")
            except FileNotFoundError:
                logger.warning("tamper_model_not_found_using_fallback")
            except Exception as e:
                logger.warning("tamper_model_load_failed", error=str(e))

    def _frequency_analysis(self, img: np.ndarray) -> float:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        f_transform = fftpack.fft2(gray)
        f_shift = fftpack.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        
        log_magnitude = np.log(1 + magnitude)
        
        high_freq_ratio = np.sum(log_magnitude[log_magnitude > np.mean(log_magnitude)]) / log_magnitude.size
        
        return float(high_freq_ratio)

    def _texture_analysis(self, img: np.ndarray) -> float:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), density=True)
        
        lbp_variance = float(np.var(lbp_hist))
        
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        blur = cv2.Laplacian(gray, cv2.CV_64F)
        blur_score = float(blur.var())
        
        anomaly_score = (lbp_variance * 10) + (edge_density * 5) + (blur_score / 1000)
        
        return min(anomaly_score, 1.0)

    def _noise_analysis(self, img: np.ndarray) -> float:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        kernel = np.ones((3, 3)) / 9
        local_mean = cv2.filter2D(gray, -1, kernel)
        local_var = cv2.filter2D(gray**2, -1, kernel) - local_mean**2
        local_std = np.sqrt(np.maximum(local_var, 0))
        
        noise_mean = np.mean(local_std)
        noise_std = np.std(local_std)
        
        noise_anomaly = 1.0 if noise_std > noise_mean * 0.5 else noise_std / (noise_mean + 1e-6)
        
        return float(min(noise_anomaly, 1.0))

    def _color_consistency_check(self, img: np.ndarray) -> float:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        h_std = np.std(h)
        s_std = np.std(s)
        
        consistency = 1.0 - min((h_std + s_std) / 180.0, 1.0)
        
        return float(consistency)

    def _detect_paint_overlays(self, img: np.ndarray) -> list[BoundingBox]:
        regions = []
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        edges = cv2.Canny(gray, 30, 100)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000 and area < (img.shape[0] * img.shape[1] * 0.3):
                x, y, w, h = cv2.boundingRect(contour)
                
                roi = img[y:y+h, x:x+w]
                texture_score = self._texture_analysis(roi)
                
                if texture_score > 0.6:
                    regions.append(BoundingBox(x=x, y=y, width=w, height=h))
        
        return regions

    async def detect_tampering(self, image_path: str) -> TamperResult:
        logger.info("tamper_detection_started", image_path=image_path)
        
        img = cv2.imread(image_path)
        if img is None:
            raise DocumentProcessingError(f"Failed to load image: {image_path}")
        
        self._load_model()
        
        tamper_confidence = 0.0
        tamper_regions = []
        
        if self._model is not None:
            try:
                pil_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pil_img = cv2.resize(pil_img, (512, 512))
                tensor = torch.from_numpy(pil_img).permute(2, 0, 1).float() / 255.0
                tensor = tensor.unsqueeze(0)
                
                with torch.no_grad():
                    mask = self._model(tensor)
                
                mask_np = mask.squeeze().numpy()
                mask_binary = (mask_np > self.config.confidence_threshold).astype(np.uint8)
                
                contours, _ = cv2.findContours(mask_binary * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                h_ratio = img.shape[0] / 512
                w_ratio = img.shape[1] / 512
                
                for contour in contours:
                    if cv2.contourArea(contour) > 100:
                        x, y, w, h = cv2.boundingRect(contour)
                        tamper_regions.append(BoundingBox(
                            x=int(x * w_ratio),
                            y=int(y * h_ratio),
                            width=int(w * w_ratio),
                            height=int(h * h_ratio),
                        ))
                
                tamper_confidence = float(np.mean(mask_np))
                
            except Exception as e:
                logger.warning("tamper_model_inference_failed", error=str(e))
        
        texture_anomaly_score = 0.0
        if self.config.texture_analysis_enabled:
            texture_anomaly_score = self._texture_analysis(img)
            
            paint_regions = self._detect_paint_overlays(img)
            tamper_regions.extend(paint_regions)
        
        frequency_score = 0.0
        if self.config.frequency_analysis_enabled:
            frequency_score = self._frequency_analysis(img)
            texture_anomaly_score = min((texture_anomaly_score + frequency_score) / 2, 1.0)
        
        noise_score = self._noise_analysis(img)
        color_consistency = self._color_consistency_check(img)
        
        combined_anomaly = min(
            texture_anomaly_score * 0.4 +
            noise_score * 0.3 +
            (1 - color_consistency) * 0.3,
            1.0
        )
        
        tamper_confidence = max(tamper_confidence, combined_anomaly)
        tamper_confidence = min(tamper_confidence, 1.0)
        
        result = TamperResult(
            tamper_confidence=tamper_confidence,
            tampered_regions=tamper_regions[:10],
            texture_anomaly_score=combined_anomaly,
        )
        
        logger.info(
            "tamper_detection_complete",
            confidence=tamper_confidence,
            texture_score=texture_anomaly_score,
            regions_found=len(tamper_regions),
        )
        
        return result
