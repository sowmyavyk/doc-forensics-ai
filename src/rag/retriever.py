from typing import Protocol, runtime_checkable
from abc import ABC, abstractmethod

from src.common.models.rag import RetrievalContext, RetrievalResult, RetrievedContext


@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, context: RetrievalContext) -> RetrievalResult:
        ...


class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, context: RetrievalContext) -> RetrievalResult:
        pass
    
    def _build_query(self, context: RetrievalContext) -> str:
        if context.query_type.value == "template_lookup":
            return f"document_type:{context.document_type} page:{context.page_index}"
        elif context.query_type.value == "rule_validation":
            features = ", ".join(context.detected_features.keys())
            return f"validate {context.document_type} with features: {features}"
        else:
            return context.document_type
