from typing import Optional

from src.common.models.rag import (
    RAGConfig,
    RetrievalContext,
    RetrievalMethod,
    QueryType,
    RetrievalResult,
)
from src.common.models.knowledge import KnowledgeBaseEntry, DocumentTemplate
from src.common.rag.hybrid_retriever import HybridRetriever


class RAGEngine:
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self.retriever = HybridRetriever(
            bm25_weight=0.6,
            dense_weight=0.4
        )
        self._initialized = False
    
    def _initialize(self, knowledge_base: dict) -> None:
        if self._initialized:
            return
        
        print(f"initializing_rag_engine with method: {self.config.retrieval_method.value}")
        
        if self.config.retrieval_method == RetrievalMethod.HYBRID:
            self.retriever.initialize(knowledge_base)
        elif self.config.retrieval_method == RetrievalMethod.BM25:
            self.retriever.bm25_retriever._initialize_index(knowledge_base)
        
        self._initialized = True
        print("rag_engine_initialized")
    
    def retrieve_template(
        self,
        document_type: str,
        page_index: int = 0,
        detected_features: Optional[dict] = None,
    ) -> RetrievalResult:
        context = RetrievalContext(
            document_type=document_type,
            page_index=page_index,
            detected_features=detected_features or {},
            query_type=QueryType.TEMPLATE_LOOKUP,
        )
        
        return self.retriever.retrieve(context)
    
    def retrieve_rules(
        self,
        document_type: str,
        features: dict,
    ) -> RetrievalResult:
        context = RetrievalContext(
            document_type=document_type,
            detected_features=features,
            query_type=QueryType.RULE_VALIDATION,
        )
        
        return self.retriever.retrieve(context)
    
    def find_similar_documents(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> RetrievalResult:
        context = RetrievalContext(
            document_type=query_text,
            query_type=QueryType.SIMILARITY_SEARCH,
        )
        
        return self.retriever.retrieve(context)


class KnowledgeBaseRAG:
    def __init__(self):
        self.rag_config = RAGConfig(
            retrieval_method=RetrievalMethod.HYBRID,
            top_k=3,
            enable_reranking=False,
        )
        self.rag_engine = RAGEngine(self.rag_config)
        self._knowledge_base: dict[str, KnowledgeBaseEntry] = {}
        self._initialized = False
    
    def _initialize_knowledge_base(self, knowledge_base: dict) -> None:
        if self._initialized:
            return
        
        self._knowledge_base = knowledge_base
        self.rag_engine._initialize(self._knowledge_base)
        
        self._initialized = True
    
    def set_knowledge_base(self, knowledge_base: dict) -> None:
        self._initialize_knowledge_base(knowledge_base)
        
        self._initialized = True
    
    def retrieve_document_template(
        self,
        detected_type: str,
        features: dict,
        knowledge_base: Optional[dict] = None,
    ) -> tuple[Optional[DocumentTemplate], float]:
        if not self._initialized and knowledge_base:
            self.set_knowledge_base(knowledge_base)
        
        if not self._initialized:
            return None, 0.0
        
        result = self.rag_engine.retrieve_template(
            document_type=detected_type,
            detected_features=features,
        )
        
        if not result.results:
            return None, 0.0
        
        best_match = result.results[0]
        template_entry = self._knowledge_base.get(best_match.document_type)
        
        if template_entry:
            return template_entry.template, best_match.confidence
        
        return None, 0.0
    
    def validate_with_retrieved_rules(
        self,
        document_type: str,
        features: dict,
        knowledge_base: Optional[dict] = None,
    ) -> dict:
        if not self._initialized and knowledge_base:
            self.set_knowledge_base(knowledge_base)
        
        if not self._initialized:
            return {"retrieved_rules": [], "top_confidence": 0.0, "total_matches": 0}
        
        result = self.rag_engine.retrieve_rules(document_type, features)
        
        return {
            "retrieved_rules": [r.dict() for r in result.results],
            "top_confidence": result.results[0].confidence if result.results else 0.0,
            "total_matches": result.total_found,
        }
