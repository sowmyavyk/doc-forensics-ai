from typing import Optional
import asyncio
from src.common.core.logging import get_logger

logger = get_logger(__name__)


async def search_web(query: str, num_results: int = 5) -> list[dict]:
    try:
        from websearch import websearch as ws
        results = ws(query, num_results=num_results)
        return [
            {"title": r.get("title", ""), "snippet": r.get("description", ""), "url": r.get("url", "")}
            for r in results
        ]
    except ImportError:
        logger.warning("websearch_not_available", query=query)
        return [
            {"title": "Document Structure Reference", "snippet": "Standard document fields for verification", "url": ""}
        ]
    except Exception as e:
        logger.error("search_failed", error=str(e))
        return []


class WebSearchTool:
    @staticmethod
    async def search_document_info(document_type: str) -> dict:
        query = f"{document_type} India document format fields security features"
        results = await search_web(query, 5)
        
        return {
            "query": query,
            "results": results,
            "document_type": document_type,
        }
