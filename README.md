# DocCheck - Document Tampering Detection System

Production-grade document tampering detection using ML + RAG following RALM patterns from research.

## Architecture (RALM-based)

```
┌─────────────────────────────────────────────────────────────────┐
│                      Document Upload                            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Phase 1: Scanner Service                                       │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐   │
│  │ Image Norm  │─▶│Edge Detection│─▶│Perspective Correct. │   │
│  └─────────────┘  └──────────────┘  └─────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Phase 2: Layout Service (LayoutLMv3)                          │
│  ┌────────────┐  ┌──────────────┐  ┌────────────────────┐      │
│  │Text Regions│  │Handwriting   │  │ Logo Detection    │      │
│  └────────────┘  └──────────────┘  └────────────────────┘      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Phase 3: Tamper Detection (ML Model)                          │
│  ┌────────────┐  ┌──────────────┐  ┌────────────────────┐      │
│  │ Texture    │  │ Frequency    │  │ Noise Analysis    │      │
│  │ Analysis   │  │ Analysis     │  │                    │      │
│  └────────────┘  └──────────────┘  └────────────────────┘      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Phase 4: RAG-Based Validation (RALM Patterns)                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  RAG Engine                                             │   │
│  │  ┌────────────┐  ┌─────────────┐  ┌─────────────────┐  │   │
│  │  │ BM25       │  │ Dense       │  │ Hybrid          │  │   │
│  │  │ Retriever  │  │ Retriever   │  │ Retriever       │  │   │
│  │  └────────────┘  └─────────────┘  └─────────────────┘  │   │
│  │         │               │               │            │   │
│  │         └───────────────┼───────────────┘            │   │
│  │                         ▼                            │   │
│  │              Knowledge Base Index                   │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Phase 5: Decision Engine                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ MorphScore = 0.35*tamper + 0.25*texture + 0.20*OCR     │   │
│  │           + 0.10*logo + 0.10*watermark                  │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

## RAG Module (Following RALM Paper)

Based on "Retrieval-Augmented Language Models" research paper patterns:

### Retrieval Methods

```python
from src.rag.engine import KnowledgeBaseRAG
from src.common.models.rag import RetrievalMethod

# BM25 (Sparse Retrieval) - Section 4.1
rag = KnowledgeBaseRAG()
rag.set_knowledge_base(kb)

# Dense (Embedding-based) - Section 4.2
template, conf = rag.retrieve_document_template('pan_card', features)

# Hybrid (BM25 + Dense) - Section 4.3
rules = rag.validate_with_retrieved_rules('pan_card', features)
```

### Components

| Component | File | Description |
|-----------|------|-------------|
| BM25 Retriever | `rag/bm25_retriever.py` | Sparse retrieval with TF-IDF |
| Dense Retriever | `rag/dense_retriever.py` | Embedding-based similarity |
| Hybrid Retriever | `rag/hybrid_retriever.py` | Combined scoring |
| RAG Engine | `rag/engine.py` | Orchestrates retrieval |

## Services

| Service | Phase | Description |
|---------|-------|-------------|
| document-service | 0 | Upload & storage |
| scanner-service | 1 | Image normalization |
| layout-service | 2 | LayoutLMv3 detection |
| tamper-service | 3 | ML + texture analysis |
| knowledge-service | 4 | Template storage |
| decision-service | 5 | Morph score engine |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the API
uvicorn src.main:app --reload

# API Endpoints
POST /upload          # Upload document
POST /analyze/{id}    # Run full pipeline
GET  /health          # Health check
```

## Configuration

Edit `config/config.yaml` to adjust:
- Weights for morph score calculation
- RAG retrieval method (BM25/Dense/Hybrid)
- ML model settings

## RAG Query Types

```python
from src.common.models.rag import QueryType

# Template lookup - find matching document template
QueryType.TEMPLATE_LOOKUP

# Rule validation - retrieve security rules
QueryType.RULE_VALIDATION

# Similarity search - find similar documents
QueryType.SIMILARITY_SEARCH
```
