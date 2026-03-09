"""
Multi-Modal Fusion Layer

Combines features from:
- Visual features (layout/tamper)
- Textual features (OCR)
- Frequency domain features (DCT)
- Structure features (Bayesian)

Inspired by DocForgeNet's cross-stream attention
"""

import numpy as np
from typing import Dict, List, Optional
import torch
import torch.nn as nn
from dataclasses import dataclass

from src.common.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FusionFeatures:
    """Combined multi-modal features"""
    visual_features: np.ndarray
    textual_features: np.ndarray
    frequency_features: np.ndarray
    structure_features: np.ndarray
    combined_embedding: np.ndarray


class FeatureEncoder(nn.Module):
    """Encode different modality features into fixed-size vectors"""
    
    def __init__(self, input_dim: int = 512, embedding_dim: int = 128):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, embedding_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class CrossModalAttention(nn.Module):
    """Cross-modal attention for fusing different feature types"""
    
    def __init__(self, embed_dim: int = 128, num_heads: int = 4):
        super().__init__()
        
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.1)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, features_list: List[torch.Tensor]) -> torch.Tensor:
        # Stack features as sequence
        if len(features_list) == 0:
            return torch.zeros(1, 128)
        
        # Pad to same length
        max_len = max(f.shape[0] for f in features_list)
        padded = []
        
        for f in features_list:
            if f.shape[0] < max_len:
                padding = torch.zeros(max_len - f.shape[0], f.shape[1])
                f = torch.cat([f, padding], dim=0)
            padded.append(f)
        
        stacked = torch.stack(padded)  # (num_modalities, seq_len, embed_dim)
        
        # Apply attention
        output, _ = self.attention(stacked, stacked, stacked)
        
        # Mean pool
        return output.mean(dim=0).mean(dim=0)


class MultiModalFusion(nn.Module):
    """
    Multi-modal fusion network combining visual, textual, frequency, and structure features
    """
    
    def __init__(self):
        super().__init__()
        
        self.visual_encoder = FeatureEncoder(512, 128)
        self.textual_encoder = FeatureEncoder(256, 128)
        self.frequency_encoder = FeatureEncoder(64, 128)
        self.structure_encoder = FeatureEncoder(128, 128)
        
        self.cross_attention = CrossModalAttention(128, 4)
        
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
    
    def forward(
        self,
        visual: torch.Tensor,
        textual: torch.Tensor,
        frequency: torch.Tensor,
        structure: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # Encode each modality
        vis_emb = self.visual_encoder(visual)
        txt_emb = self.textual_encoder(textual)
        freq_emb = self.frequency_encoder(frequency)
        stru_emb = self.structure_encoder(structure)
        
        # Cross-modal attention
        fused = self.cross_attention([vis_emb, txt_emb, freq_emb, stru_emb])
        
        # Classification
        forgery_score = self.classifier(fused)
        
        return {
            "fused_features": fused,
            "forgery_probability": forgery_score,
            "modality_scores": {
                "visual": vis_emb.mean().item(),
                "textual": txt_emb.mean().item(),
                "frequency": freq_emb.mean().item(),
                "structure": stru_emb.mean().item(),
            }
        }


class MultiModalFusionService:
    """
    Service for fusing multi-modal features
    """
    
    def __init__(self):
        self._model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def _load_model(self):
        if self._model is None:
            try:
                logger.info("loading_multimodal_fusion")
                self._model = MultiModalFusion()
                self._model.to(self.device)
                self._model.eval()
                logger.info("fusion_model_ready")
            except Exception as e:
                logger.warning("fusion_model_load_failed", error=str(e))
                self._model = None
    
    def _encode_visual_features(self, layout_result, tamper_result) -> np.ndarray:
        """Encode visual features from layout and tamper"""
        features = []
        
        # Layout features
        if layout_result:
            features.extend([
                len(layout_result.text_regions) / 100.0,
                len(layout_result.logo_regions) / 5.0,
                len(layout_result.table_regions) / 10.0,
            ])
        
        # Tamper features
        if tamper_result:
            features.extend([
                tamper_result.tamper_confidence,
                tamper_result.texture_anomaly_score,
                len(tamper_result.tampered_regions) / 20.0,
            ])
        
        # Pad to fixed size
        while len(features) < 512:
            features.append(0.0)
        
        return np.array(features[:512], dtype=np.float32)
    
    def _encode_textual_features(self, ocr_result) -> np.ndarray:
        """Encode textual features from OCR"""
        features = []
        
        if ocr_result:
            features.extend([
                len(ocr_result.text) / 1000.0,
                len(ocr_result.words) / 100.0,
                ocr_result.alignment_error_score,
                ocr_result.handwriting_region_score,
            ])
        
        # Pad
        while len(features) < 256:
            features.append(0.0)
        
        return np.array(features[:256], dtype=np.float32)
    
    def _encode_frequency_features(self, image_path: str) -> np.ndarray:
        """Encode frequency domain features"""
        import cv2
        from scipy import fftpack
        
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return np.zeros(64, dtype=np.float32)
        
        f_transform = fftpack.fft2(img)
        f_shift = fftpack.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        
        # Extract statistics
        features = [
            np.mean(magnitude) / 1000,
            np.std(magnitude) / 1000,
            np.max(magnitude) / 10000,
            np.min(magnitude),
        ]
        
        # Add histogram
        hist, _ = np.histogram(magnitude.flatten(), bins=20)
        hist = hist / (hist.sum() + 1e-6)
        features.extend(hist.tolist())
        
        while len(features) < 64:
            features.append(0.0)
        
        return np.array(features[:64], dtype=np.float32)
    
    def _encode_structure_features(self, structure_result) -> np.ndarray:
        """Encode Bayesian structure features"""
        features = []
        
        if structure_result:
            features.extend([
                structure_result.get("anomaly_score", 0.0),
                structure_result.get("template_confidence", 0.0),
                len(structure_result.get("regions", [])) / 20.0,
            ])
        
        # Pad
        while len(features) < 128:
            features.append(0.0)
        
        return np.array(features[:128], dtype=np.float32)
    
    async def fuse(
        self,
        layout_result,
        ocr_result,
        tamper_result,
        structure_result,
        image_path: str,
    ) -> Dict:
        """Fuse multi-modal features and return forgery assessment"""
        
        self._load_model()
        
        # Encode features
        visual = self._encode_visual_features(layout_result, tamper_result)
        textual = self._encode_textual_features(ocr_result)
        frequency = self._encode_frequency_features(image_path)
        structure = self._encode_structure_features(structure_result)
        
        if self._model is not None:
            try:
                # Convert to tensors
                visual_t = torch.from_numpy(visual).unsqueeze(0).to(self.device)
                textual_t = torch.from_numpy(textual).unsqueeze(0).to(self.device)
                frequency_t = torch.from_numpy(frequency).unsqueeze(0).to(self.device)
                structure_t = torch.from_numpy(structure).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    result = self._model(visual_t, textual_t, frequency_t, structure_t)
                
                return {
                    "forgery_probability": float(result["forgery_probability"].item()),
                    "modality_scores": {k: float(v) for k, v in result["modality_scores"].items()},
                    "fused": True,
                }
                
            except Exception as e:
                logger.warning("fusion_inference_failed", error=str(e))
        
        # Fallback: weighted combination
        return self._fallback_fusion(visual, textual, frequency, structure)
    
    def _fallback_fusion(
        self,
        visual: np.ndarray,
        textual: np.ndarray,
        frequency: np.ndarray,
        structure: np.ndarray,
    ) -> Dict:
        """Fallback fusion without deep learning"""
        
        # Calculate individual scores
        visual_score = min(np.mean(visual[:3]) * 2, 1.0) if len(visual) > 0 else 0.0
        textual_score = min(np.mean(textual[:4]) * 3, 1.0) if len(textual) > 0 else 0.0
        frequency_score = min(np.mean(frequency[:4]) * 5, 1.0) if len(frequency) > 0 else 0.0
        structure_score = min(np.mean(structure[:3]) * 3, 1.0) if len(structure) > 0 else 0.0
        
        # Weighted combination
        combined_score = (
            0.3 * visual_score +
            0.25 * textual_score +
            0.25 * frequency_score +
            0.2 * structure_score
        )
        
        return {
            "forgery_probability": combined_score,
            "modality_scores": {
                "visual": visual_score,
                "textual": textual_score,
                "frequency": frequency_score,
                "structure": structure_score,
            },
            "fused": False,
        }
