import time
import numpy as np

from src.common.models.rag import RetrievalContext, RetrievalResult, RetrievedContext, RetrievalMethod
from src.common.rag.retriever import BaseRetriever


class DenseRetriever:
    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.document_embeddings: dict[str, np.ndarray] = {}
        self.document_metadata: dict[str, dict] = {}
        self._initialized = False
    
    def _build_query(self, context: RetrievalContext) -> str:
        if context.query_type.value == "template_lookup":
            return f"document_type:{context.document_type} page:{context.page_index}"
        elif context.query_type.value == "rule_validation":
            features = ", ".join(context.detected_features.keys())
            return f"validate {context.document_type} with features: {features}"
        else:
            return context.document_type
    
    def _initialize_embeddings(self, knowledge_base: dict) -> None:
        if self._initialized:
            return
        
        for doc_type, entry in knowledge_base.items():
            embedding = self._create_embedding(doc_type, entry)
            self.document_embeddings[doc_type] = embedding
            self.document_metadata[doc_type] = {
                "document_type": doc_type,
                "description": entry.template.description,
            }
        
        self._initialized = True
    
    def _create_embedding(self, doc_type: str, entry) -> np.ndarray:
        np.random.seed(hash(doc_type) % (2**32))
        embedding = np.random.randn(self.embedding_dim)
        embedding = embedding / np.linalg.norm(embedding)
        return embedding
    
    def _compute_similarity(self, query_embedding: np.ndarray, doc_embedding: np.ndarray) -> float:
        return float(np.dot(query_embedding, doc_embedding))
    
    def retrieve(self, context: RetrievalContext) -> RetrievalResult:
        start_time = time.time()
        
        query = self._build_query(context)
        query_embedding = self._create_embedding(query, None)
        
        similarities = []
        for doc_id, doc_embedding in self.document_embeddings.items():
            sim = self._compute_similarity(query_embedding, doc_embedding)
            similarities.append((doc_id, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for doc_id, score in similarities[:5]:
            results.append(RetrievedContext(
                document_type=doc_id,
                confidence=score,
                source="dense_index",
                metadata={"similarity": score}
            ))
        
        latency_ms = int((time.time() - start_time) * 1000)
        
        return RetrievalResult(
            query=query,
            method=RetrievalMethod.DENSE,
            results=results,
            total_found=len(results),
            latency_ms=latency_ms,
        )
