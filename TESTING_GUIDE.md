# DocCheck Testing Guide

## Quick Start

### 1. Install Dependencies

```bash
cd /Users/vyakaranamsowmya/Desktop/doccheck
pip install -r requirements.txt
```

### 2. Run the Server

```bash
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Test the API

#### Health Check
```bash
curl http://localhost:8000/health
```

---

## How to Use

### Step 1: Train Templates (Optional but Recommended)

Upload 2 genuine template images for your document type:

```bash
curl -X POST "http://localhost:8000/template/train?document_type=pan_card" \
  -F "file=@/path/to/genuine_pan_card_1.jpg"
```

Upload a second template:
```bash
curl -X POST "http://localhost:8000/template/train?document_type=pan_card" \
  -F "file=@/path/to/genuine_pan_card_2.jpg"
```

List trained templates:
```bash
curl http://localhost:8000/template/list
```

### Step 2: Analyze a Document (Forensic Report)

#### Using Forensic Analysis (Recommended - Detailed Report)

```bash
curl -X POST "http://localhost:8000/forensic/analyze?document_type=pan_card" \
  -F "file=@/path/to/test_document.jpg"
```

**Response Example:**
```json
{
  "decision": "REJECTED",
  "summary": "Document REJECTED. Issues found: CRITICAL: Logo Mismatch; WARNING: Text Tampering",
  "confidence": 0.82,
  "document_type": "pan_card",
  "anomalies": [
    {
      "type": "logo_mismatch",
      "description": "Logo color distribution differs significantly from template - possible logo replacement",
      "severity": "HIGH",
      "confidence": 0.88,
      "location": {"x": 50, "y": 20, "width": 100, "height": 100},
      "evidence": {"histogram_similarity": 0.45}
    },
    {
      "type": "text_tampering",
      "description": "Low OCR confidence (35%) suggests text may have been overwritten",
      "severity": "HIGH",
      "confidence": 0.65,
      "location": {"x": 100, "y": 200, "width": 150, "height": 25},
      "evidence": {"ocr_confidence": 0.35}
    }
  ]
}
```

#### Using Template Analysis

```bash
curl -X POST "http://localhost:8000/template/analyze?document_type=pan_card" \
  -F "file=@/path/to/test_document.jpg"
```

### Step 3: Full Pipeline Analysis

```bash
# Upload document
curl -X POST "http://localhost:8000/upload" \
  -F "file=@/path/to/test_document.jpg"

# Get document_id from response, then analyze
curl -X POST "http://localhost:8000/analyze/{document_id}"
```

---

## API Endpoints Summary

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/forensic/analyze` | POST | **Main endpoint** - Detailed forensic report |
| `/template/train` | POST | Train template from image |
| `/template/analyze` | POST | Analyze with template comparison |
| `/template/list` | GET | List trained templates |
| `/agent/analyze` | POST | Agentic AI analysis |
| `/upload` | POST | Upload document |
| `/analyze/{id}` | POST | Full pipeline analysis |
| `/services/tamper` | POST | Standalone tamper detection |
| `/services/signature` | POST | Signature verification |
| `/services/layout` | POST | Layout analysis |
| `/db/templates` | GET | Database templates |
| `/db/analyses` | GET | Database analyses |
| `/db/stats` | GET | System statistics |

---

## Testing with Python Script

Run the test script:

```bash
python test_doccheck.py
```

---

## Understanding the Forensic Report

### Decision Types
- **APPROVED**: Document appears authentic
- **REJECTED**: Clear forgery indicators found
- **NEEDS_REVIEW**: Some issues, manual check needed

### Anomaly Types

| Type | Meaning |
|------|---------|
| `text_tampering` | Text overwritten, added, or removed |
| `logo_mismatch` | Logo replaced or altered |
| `photo_tampering` | Photo replaced or manipulated |
| `edge_tampering` | Document edges cropped or modified |
| `blur_detected` | Unnatural blur found |
| `overlay_detected` | Paint-over or whiteout detected |
| `compression_artifact` | Inconsistent compression |
| `noise_inconsistency` | Noise pattern mismatch |

### Severity Levels
- **HIGH**: Strong indicator of forgery
- **MEDIUM**: Potential issue, needs attention
- **LOW**: Minor deviation, likely authentic

---

## Directory Structure

```
doccheck/
├── data/
│   ├── uploads/        # Uploaded documents
│   ├── templates/      # Trained templates
│   └── db/             # GraphQL database
├── src/
│   ├── forensic_service/    # Forensic report service
│   ├── template_service/   # Template training
│   ├── scanner_service/    # Document preprocessing
│   ├── layout_service/    # Layout analysis
│   ├── tamper_service/    # Tamper detection
│   ├── ocr_service/       # Text extraction
│   ├── signature_service/ # Signature verification
│   ├── fusion_service/    # Multi-modal fusion
│   ├── agent_service/     # Agentic AI
│   ├── database_service/  # GraphQL DB
│   └── main.py            # API server
├── config/
│   └── config.yaml
├── test_doccheck.py
└── README.md
```

---

## Example: Full Workflow

```bash
# 1. Start server
uvicorn src.main:app --reload

# 2. In another terminal - Train template
curl -X POST "http://localhost:8000/template/train?document_type=pan_card" \
  -F "file=@./data/templates/real_pan_1.jpg"

curl -X POST "http://localhost:8000/template/train?document_type=pan_card" \
  -F "file=@./data/templates/real_pan_2.jpg"

# 3. List templates
curl http://localhost:8000/template/list

# 4. Analyze suspicious document
curl -X POST "http://localhost:8000/forensic/analyze?document_type=pan_card" \
  -F "file=@./data/uploads/suspicious_doc.jpg"

# 5. View results
# You'll get a detailed report showing:
# - What specifically is wrong (logo, text, photo, edges, etc.)
# - Where in the document (bounding boxes)
# - How confident the system is
# - Natural language explanations
```

---

## Troubleshooting

### Model not loading?
- Some models require internet to download on first run
- Check logs for specific errors

### Slow performance?
- First run downloads models (~500MB)
- Use GPU for faster processing if available

### No anomalies detected?
- Document may be authentic!
- Or add more template images for better comparison
