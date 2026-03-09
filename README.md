# DocCheck - State-of-the-Art Document Forgery Detection System

Production-grade document forgery detection using transformer-based architectures, multi-modal fusion, and agentic AI.

## Architecture Overview

```
Document Upload
     ↓
┌─────────────────────────────────────────────────────────────────┐
│  Scanner Service (DocTr + deepdoctection)                      │
│  - Deep learning-based deskewing                              │
│  - Document enhancement                                        │
│  - Perspective correction                                      │
└─────────────────────────────────────────────────────────────────┘
     ↓
┌─────────────────────────────────────────────────────────────────┐
│  Layout Service (LayoutLMv3 + Transformers)                    │
│  - Semantic layout analysis                                    │
│  - Instance segmentation (titles, tables, figures)           │
│  - Reading order detection                                     │
└─────────────────────────────────────────────────────────────────┘
     ↓
┌─────────────────────────────────────────────────────────────────┐
│  OCR Service (EasyOCR + LayoutLM)                            │
│  - Text extraction with bounding boxes                        │
│  - Structure understanding                                     │
│  - Handwriting detection                                       │
└─────────────────────────────────────────────────────────────────┘
     ↓
┌─────────────────────────────────────────────────────────────────┐
│  Tamper Detection (DocForgeNet + PatchViT)                   │
│  - Dual cross-stream fusion (CNN + Transformer)              │
│  - DCT frequency features                                     │
│  - Cross-linear attention fusion                              │
│  - Texture, noise, frequency analysis                         │
└─────────────────────────────────────────────────────────────────┘
     ↓
┌─────────────────────────────────────────────────────────────────┐
│  Signature Verification (YOLO + Siamese)                      │
│  - YOLO11 for signature localization                          │
│  - Siamese network for verification                           │
│  - Explainable AI (Integrated Gradients)                      │
└─────────────────────────────────────────────────────────────────┘
     ↓
┌─────────────────────────────────────────────────────────────────┐
│  Multi-Modal Fusion Layer                                     │
│  - Visual + Textual + Frequency + Structure features          │
│  - Cross-modal attention                                       │
└─────────────────────────────────────────────────────────────────┘
     ↓
┌─────────────────────────────────────────────────────────────────┐
│  Agentic AI System                                            │
│  - Orchestrator Agent (workflow coordination)                 │
│  - Verification Agent (cross-checking)                        │
│  - Explainability Agent (human-readable reports)             │
│  - Learning Agent (improves over time)                        │
└─────────────────────────────────────────────────────────────────┘
     ↓
┌─────────────────────────────────────────────────────────────────┐
│  GraphQL Database Layer                                       │
│  - Template storage                                            │
│  - Analysis history                                            │
│  - Agent memory system                                         │
└─────────────────────────────────────────────────────────────────┘
     ↓
     Final Decision (APPROVED / REJECTED / NEEDS_REVIEW)
```

## Key Technologies

| Component | Technology | Provider |
|-----------|------------|----------|
| Scanner Enhancement | DocTr, deepdoctection | Academic |
| Layout Analysis | LayoutLMv3, SwinDocSegmenter | HuggingFace |
| OCR | EasyOCR + LayoutLM | HuggingFace |
| Tamper Detection | DocForgeNet, PatchViT | Custom Implementation |
| Signature Verification | YOLO11 + Siamese Network | Ultralytics + Custom |
| Multi-Modal Fusion | Cross-Modal Attention | Custom |
| Database | GraphQL (Ariadne-style) | Custom |
| AI Agents | VILLAIN/Terminators patterns | Custom |

## Features

- **Transformer-based Layout Analysis**: Uses LayoutLMv3 for semantic understanding of document structure
- **DocForgeNet Tamper Detection**: Dual-stream CNN + Transformer with DCT frequency features
- **Signature Verification**: YOLO-based detection + Siamese network verification with explanations
- **Multi-Modal Fusion**: Combines visual, textual, frequency, and structure features
- **Agentic AI**: Multi-agent system with verification, explanation, and continuous learning
- **GraphQL Database**: Complete audit trail, template management, agent memory

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the API
uvicorn src.main:app --reload

# API Endpoints
POST /upload              # Upload document
POST /analyze/{id}        # Run full pipeline
POST /agent/analyze       # Agentic AI analysis
POST /template/train      # Train template
GET  /health              # Health check
```

## API Endpoints

### Document Operations
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/upload` | POST | Upload document |
| `/analyze/{id}` | POST | Full pipeline analysis |
| `/document/{id}` | GET | Get analysis result |
| `/document/{id}` | DELETE | Delete document |

### Template Management
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/template/train` | POST | Train on template image |
| `/template/analyze` | POST | Analyze with template |
| `/template/list` | GET | List trained templates |

### Agentic AI
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/agent/analyze` | POST | Agentic AI analysis |
| `/agent/learning` | GET | Get learned patterns |

### Individual Services
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/services/tamper` | POST | Standalone tamper detection |
| `/services/signature` | POST | Signature verification |
| `/services/layout` | POST | Layout analysis |
| `/services/ocr` | POST | Text extraction |

### Database
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/db/templates` | GET | List templates |
| `/db/analyses` | GET | List analyses |
| `/db/stats` | GET | System statistics |

## Document Type Support

- PAN Card
- Aadhar Card
- Passport
- Driver's License
- Bank Statement
- Custom Templates (user-uploaded)

## Morph Score Calculation

```
morph_score = 
  0.25 × tamper_model +
  0.15 × texture_anomaly +
  0.10 × ocr_alignment_error +
  0.10 × logo_mismatch +
  0.05 × watermark_mismatch +
  0.25 × fusion_score +
  0.10 × signature_score
```

Decision: If morph_score > 0.6 → REJECTED

## Configuration

Edit `config/config.yaml` to adjust:
- Weights for morph score calculation
- Model settings (device, batch size)
- Scanner preprocessing options

## Models

### Pre-trained Models Used
- `microsoft/layoutlmv3-base` - Layout understanding
- `google/vit-base-patch16-224` - Vision Transformer (optional)
- EasyOCR - Text extraction
- YOLO11n - Object detection (optional)

### Custom Models
- DocForgeNet - Dual-stream tamper detection
- PatchViT - Lightweight forgery detector (69K params)
- SiameseNetwork - Signature verification

## Installation Requirements

```txt
fastapi
uvicorn
torch
transformers
opencv-python
numpy
scipy
scikit-image
easyocr
ultralytics
pydantic
```

## License

MIT License
