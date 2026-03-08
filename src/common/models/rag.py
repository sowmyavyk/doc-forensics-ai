from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class RetrievalMethod(str, Enum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


class QueryType(str, Enum):
    TEMPLATE_LOOKUP = "template_lookup"
    RULE_VALIDATION = "rule_validation"
    SIMILARITY_SEARCH = "similarity_search"


class RetrievalContext(BaseModel):
    document_type: str
    page_index: int = 0
    detected_features: dict = Field(default_factory=dict)
    query_type: QueryType = QueryType.TEMPLATE_LOOKUP


class RetrievedContext(BaseModel):
    document_type: str
    confidence: float
    source: str
    metadata: dict = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    query: str
    method: RetrievalMethod
    results: list[RetrievedContext]
    total_found: int = 0
    latency_ms: int = 0


class RAGConfig(BaseModel):
    retrieval_method: RetrievalMethod = RetrievalMethod.BM25
    top_k: int = 5
    min_confidence: float = 0.5
    enable_reranking: bool = False
    cache_results: bool = True
