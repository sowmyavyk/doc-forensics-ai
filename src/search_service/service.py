from typing import Optional
import json
from src.common.core.logging import get_logger
from src.common.models.knowledge import DocumentTemplate

logger = get_logger(__name__)


class DocumentSearchService:
    def __init__(self):
        self._cache: dict = {}
    
    async def search_document_structure(self, document_type: str) -> dict:
        from src.common.core.websearch import search_web
        
        query = f"{document_type} document structure layout fields format India"
        results = await search_web(query, num_results=5)
        
        structured_info = {
            "document_type": document_type,
            "search_results": results,
            "extracted_fields": [],
            "validation_hints": [],
        }
        
        for result in results:
            title = result.get("title", "").lower()
            snippet = result.get("snippet", "").lower()
            
            if "pan" in document_type.lower():
                if "name" in snippet or "pan" in title:
                    structured_info["extracted_fields"].extend([
                        "Full Name", "PAN Number", "Date of Birth", 
                        "Father Name", "Signature"
                    ])
                if "forgery" in snippet or "security" in title:
                    structured_info["validation_hints"].append(
                        "Check for hologram, guilloche pattern"
                    )
            
            elif "aadhar" in document_type.lower():
                if "uidai" in snippet or "qr" in title:
                    structured_info["extracted_fields"].extend([
                        "Name", "Aadhaar Number", "DOB", "Photo", "QR Code"
                    ])
                if "forgery" in snippet:
                    structured_info["validation_hints"].append(
                        "Verify QR code, photo position, watermark"
                    )
        
        structured_info["extracted_fields"] = list(set(structured_info["extracted_fields"]))
        
        logger.info("document_structure_searched", 
                   doc_type=document_type, 
                   fields_found=len(structured_info["extracted_fields"]))
        
        return structured_info
    
    async def get_security_features(self, document_type: str) -> list[str]:
        search_result = await self.search_document_structure(document_type)
        return search_result.get("validation_hints", [])


class WebSearchClient:
    async def search(self, query: str, num_results: int = 5) -> list[dict]:
        from src.common.core.websearch import search_web
        return await search_web(query, num_results)
