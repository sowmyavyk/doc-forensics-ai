# 🔍 DocCheck — AI-Powered Document Forgery Detection

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge" />
</p>

> **DocCheck** is a production-grade document forgery detection system that uses **transformer-based architectures**, **multi-modal fusion**, and an **agentic AI pipeline** to detect tampered KYC and financial documents with detailed forensic reports.

---

## ✨ What It Does

Given a document image (PAN card, Aadhaar, passport, etc.), DocCheck:

- 🔎 **Detects tampered regions** — text overwriting, photo splicing, logo replacement, blur overlays
- 📍 **Localizes anomalies** — returns exact bounding boxes with severity and confidence
- 🧠 **Explains decisions** — natural language forensic reports, not just scores
- 📚 **Learns over time** — agent system records patterns and improves  
- 🏷️ **Supports custom templates** — train on your own document type in one API call

---

## 🧩 Architecture

```
Document Image
      ↓
┌─────────────────────────────────────────────────────────────────┐
│  Scanner Service  →  deskew + perspective correct + enhance    │
│  (deepdoctection / OpenCV CLAHE fallback)                      │
└─────────────────────────────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────────────────────────────┐
│  Layout Service  →  semantic region detection                   │
│  (LayoutLMv3 / deepdoctection / OpenCV fallback)               │
└─────────────────────────────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────────────────────────────┐
│  OCR Service  →  text + bounding boxes + alignment error       │
│  (EasyOCR + LayoutLMv3)                                        │
└─────────────────────────────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────────────────────────────┐
│  Tamper Detection  →  pixel-level forgery mask                 │
│  (DocForgeNet: CNN + ViT dual-stream + DCT frequency)          │
│  (PatchViT lightweight fallback — 69K params, AUC 0.97)        │
└─────────────────────────────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────────────────────────────┐
│  Signature Verification  →  detect + verify + explain          │
│  (YOLO11 localization + Siamese network + gradient saliency)   │
└─────────────────────────────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────────────────────────────┐
│  Multi-Modal Fusion  →  visual + text + frequency + structure  │
│  (Cross-modal attention network)                               │
└─────────────────────────────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────────────────────────────┐
│  Forensic Report Generator  →  human-readable anomaly report   │
│  (Per-region: type, severity, confidence, location, evidence)  │
└─────────────────────────────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────────────────────────────┐
│  Agentic AI System  →  autonomous verdict                      │
│  Orchestrator → Verifier → Explainer → Learning Agent         │
└─────────────────────────────────────────────────────────────────┘
      ↓
   APPROVED ✅  /  REJECTED ❌  /  NEEDS REVIEW ⚠️
```

---

## 🤖 Models & Libraries

| Service | Model / Library | Role |
|---|---|---|
| Scanner | `deepdoctection`, OpenCV CLAHE | Deskew, enhance, perspective |
| Layout | `microsoft/layoutlmv3-base`, `deepdoctection` | Region detection |
| OCR | `EasyOCR`, `LayoutLMv3` | Text + bounding boxes |
| Tamper Detection | Custom **DocForgeNet** (CNN + ViT + DCT) | Pixel-level forgery mask |
| Tamper (lite) | Custom **PatchViT** (69K params) | Fast fallback detector |
| ViT backbone | `google/vit-base-patch16-224` | Global context |
| Signature detect | **YOLO11** (`ultralytics`) | Signature localization |
| Signature verify | Custom **SiameseNetwork** | Contrastive similarity |
| Fusion | Custom **Cross-Modal Attention** (`PyTorch`) | Feature fusion |
| Frequency | `scipy.fftpack` DCT/FFT | Manipulation frequency analysis |
| Texture | `scikit-image` LBP | Texture anomaly |

---

## 🚀 Quick Start

```bash
# Clone the repo
git clone https://github.com/sowmyavyk/doc-forensics-ai.git
cd doccheck

# Install dependencies
pip install -r requirements.txt

# Start the API server
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

---

## 📡 Usage

### 1. Train a template (one-time setup per document type)

```bash
curl -X POST "http://localhost:8000/template/train" \
  -F "document_type=pan_card" \
  -F "file=@./genuine_pan.jpg"
```

### 2. Analyze a suspicious document

```bash
curl -X POST "http://localhost:8000/forensic/analyze" \
  -F "document_type=pan_card" \
  -F "file=@./suspicious_doc.jpg"
```

### 3. Example forensic response

```json
{
  "decision": "REJECTED",
  "summary": "Document REJECTED. 2 critical issues found.",
  "confidence": 0.87,
  "anomalies": [
    {
      "type": "text_tampering",
      "description": "Background texture inconsistency suggests text was added over existing content",
      "severity": "HIGH",
      "confidence": 0.91,
      "location": { "x": 120, "y": 200, "width": 180, "height": 25 },
      "evidence": { "bg_variance": 142.5 }
    },
    {
      "type": "logo_mismatch",
      "description": "Logo color distribution differs significantly from template — possible logo replacement",
      "severity": "HIGH",
      "confidence": 0.83,
      "location": { "x": 10, "y": 8, "width": 95, "height": 90 }
    }
  ]
}
```

---

## 🛠️ API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/forensic/analyze` | POST | **Main** — detailed forensic report |
| `/agent/analyze` | POST | Agentic AI autonomous verdict |
| `/template/train` | POST | Train template from image |
| `/template/analyze` | POST | Compare with trained template |
| `/template/list` | GET | List trained templates |
| `/upload` | POST | Upload document |
| `/analyze/{id}` | POST | Full pipeline analysis |
| `/services/tamper` | POST | Standalone tamper detection |
| `/services/signature` | POST | Signature verification |
| `/services/layout` | POST | Layout analysis |
| `/db/stats` | GET | System statistics |

---

## 🎯 Supported Document Types

- 🪪 PAN Card
- 🪪 Aadhaar Card
- 🛂 Passport
- 🚗 Driver's License
- 🏦 Bank Statement
- ➕ Any custom type (via template training)

---

## 🔬 Anomaly Types Detected

| Anomaly | What It Means |
|---|---|
| `text_tampering` | Text overwritten, added, or removed |
| `logo_mismatch` | Logo replaced or altered |
| `photo_tampering` | Photo replaced or blurred |
| `edge_tampering` | Document edges cropped or modified |
| `blur_detected` | Unnatural blur hiding manipulation |
| `overlay_detected` | Paint-over / whiteout detected |
| `compression_artifact` | Inconsistent JPEG compression |
| `noise_inconsistency` | Noise pattern mismatch (splicing) |

---

## ⚙️ Configuration

Edit `config/config.yaml` to tune:
- Model device (CPU/CUDA)
- Confidence thresholds
- Scanner DPI target
- Morph score weights

---

## 📋 Requirements

```
fastapi, uvicorn, torch, transformers, opencv-python
numpy, scipy, scikit-image, easyocr, ultralytics, pydantic
```

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🌟 If this project helped you, please give it a star!

> Built for KYC fraud detection, identity verification, and document authenticity analysis.
