import time
from typing import Optional

from src.common.models.rag import RetrievalContext, RetrievalResult, RetrievedContext, RetrievalMethod, RAGConfig
from src.common.rag.retriever import BaseRetriever
from src.common.rag.bm25_retriever import BM25Retriever
from src.common.rag.dense_retriever import DenseRetriever


class HybridRetriever(BaseRetriever):
    def __init__(self, bm25_weight: float = 0.5, dense_weight: float = 0.5):
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.bm25_retriever = BM25Retriever()
        self.dense_retriever = DenseRetriever()
        self._initialized = False
    
    def initialize(self, knowledge_base: dict) -> None:
        self.bm25_retriever._initialize_index(knowledge_base)
        self.dense_retriever._initialize_embeddings(knowledge_base)
        self._initialized = True
    
    def retrieve(self, context: RetrievalContext) -> RetrievalResult:
        start_time = time.time()
        
        bm25_result = self.bm25_retriever.retrieve(context)
        dense_result = self.dense_retriever.retrieve(context)
        
        combined_scores: dict[str, float] = {}
        bm25_max = max((r.confidence for r in bm25_result.results), default=1.0)
        dense_max = max((r.confidence for r in dense_result.results), default=1.0)
        
        for r in bm25_result.results:
            normalized = r.confidence / bm25_max if bm25_max > 0 else 0
            combined_scores[r.document_type] = normalized * self.bm25_weight
        
        for r in dense_result.results:
            normalized = r.confidence / dense_max if dense_max > 0 else 0
            if r.document_type in combined_scores:
                combined_scores[r.document_type] += normalized * self.dense_weight
            else:
                combined_scores[r.document_type] = normalized * self.dense_weight
        
        sorted_results = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        
        results = [
            RetrievedContext(
                document_type=doc_type,
                confidence=score,
                source="hybrid",
                metadata={"bm25_weight": self.bm25_weight, "dense_weight": self.dense_weight}
            )
            for doc_type, score in sorted_results[:5]
        ]
        
        latency_ms = int((time.time() - start_time) * 1000)
        
        return RetrievalResult(
            query=bm25_result.query,
            method=RetrievalMethod.HYBRID,
            results=results,
            total_found=len(results),
            latency_ms=latency_ms,
        )
