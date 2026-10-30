import time
from collections import defaultdict

import math

from src.common.models.rag import RetrievalContext, RetrievalResult, RetrievedContext, RetrievalMethod
from src.common.rag.retriever import BaseRetriever


class BM25Document:
    def __init__(self, doc_id: str, content: str, metadata: dict = None):
        self.doc_id = doc_id
        self.content = content
        self.metadata = metadata or {}
        self.tokens = self._tokenize(content)
    
    def _tokenize(self, text: str) -> list[str]:
        return text.lower().split()


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: dict[str, BM25Document] = {}
        self.doc_lengths: dict[str, float] = {}
        self.avg_doc_length: float = 0.0
        self.term_freq: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.doc_freq: dict[str, int] = defaultdict(int)
        self.N: int = 0
    
    def add_document(self, doc: BM25Document) -> None:
        self.documents[doc.doc_id] = doc
        self.doc_lengths[doc.doc_id] = len(doc.tokens)
        
        for token in set(doc.tokens):
            self.term_freq[token][doc.doc_id] += 1
            self.doc_freq[token] += 1
        
        self.N += 1
        self.avg_doc_length = sum(self.doc_lengths.values()) / self.N
    
    def _score(self, query_tokens: list[str], doc_id: str) -> float:
        doc = self.documents[doc_id]
        score = 0.0
        doc_len = self.doc_lengths[doc_id]
        
        for token in query_tokens:
            if token not in self.term_freq:
                continue
            
            tf = self.term_freq[token][doc_id]
            df = self.doc_freq[token]
            
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1)
            
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_doc_length))
            
            score += idf * (numerator / denominator)
        
        return score
    
    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        query_tokens = query.lower().split()
        
        if not query_tokens:
            return []
        
        scores = []
        for doc_id in self.documents:
            score = self._score(query_tokens, doc_id)
            if score > 0:
                scores.append((doc_id, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class BM25Retriever(BaseRetriever):
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.index = BM25Index(k1=k1, b=b)
        self._initialized = False
    
    def _initialize_index(self, knowledge_base: dict) -> None:
        if self._initialized:
            return
        
        for doc_type, entry in knowledge_base.items():
            content = self._document_to_text(entry)
            doc = BM25Document(
                doc_id=doc_type,
                content=content,
                metadata={"document_type": doc_type}
            )
            self.index.add_document(doc)
        
        self._initialized = True
    
    def _document_to_text(self, entry) -> str:
        parts = [entry.document_type, entry.template.description]
        
        if entry.template.layout:
            layout = entry.template.layout
            parts.append(f"text_regions:{layout.text_regions_expected}")
            if layout.logo_position:
                parts.append("has_logo")
            if layout.watermark_expected:
                parts.append("has_watermark")
        
        if entry.template.logo:
            logo = entry.template.logo
            parts.append(f"logo:{logo.name}")
        
        if entry.template.watermark:
            watermark = entry.template.watermark
            parts.append(f"watermark:{watermark.pattern_type}")
        
        parts.extend(entry.security_rules)
        
        return " ".join(parts)
    
    def retrieve(self, context: RetrievalContext) -> RetrievalResult:
        start_time = time.time()
        
        query = self._build_query(context)
        scores = self.index.search(query, top_k=5)
        
        results = []
        for doc_id, score in scores:
            max_score = max(s[1] for s in scores) if scores else 1.0
            confidence = min(score / max_score, 1.0) if max_score > 0 else 0.0
            
            results.append(RetrievedContext(
                document_type=doc_id,
                confidence=confidence,
                source="bm25_index",
                metadata={"score": score}
            ))
        
        latency_ms = int((time.time() - start_time) * 1000)
        
        return RetrievalResult(
            query=query,
            method=RetrievalMethod.BM25,
            results=results,
            total_found=len(results),
            latency_ms=latency_ms,
        )
