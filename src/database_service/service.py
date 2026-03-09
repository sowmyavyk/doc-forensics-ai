"""
GraphQL Database Layer for Document Forgery Detection

Provides:
- Template storage with features
- Analysis history tracking
- Agent memory system
- Query validation and security
"""

import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict
import hashlib

from src.common.core.logging import get_logger

logger = get_logger(__name__)


# In-memory storage (can be replaced with PostgreSQL/SQLite)
class InMemoryDB:
    """Simple in-memory database with file persistence"""
    
    def __init__(self, storage_path: str = "./data/db"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        self.templates: Dict[str, dict] = {}
        self.analyses: Dict[str, dict] = {}
        self.agent_memory: Dict[str, dict] = {}
        self.agent_logs: List[dict] = []
        self.learning: Dict[str, dict] = {}
        
        self._load()
    
    def _load(self):
        """Load data from disk"""
        # Load templates
        templates_file = self.storage_path / "templates.json"
        if templates_file.exists():
            with open(templates_file) as f:
                self.templates = json.load(f)
        
        # Load analyses
        analyses_file = self.storage_path / "analyses.json"
        if analyses_file.exists():
            with open(analyses_file) as f:
                self.analyses = json.load(f)
        
        # Load agent memory
        memory_file = self.storage_path / "agent_memory.json"
        if memory_file.exists():
            with open(memory_file) as f:
                self.agent_memory = json.load(f)
        
        # Load learning
        learning_file = self.storage_path / "learning.json"
        if learning_file.exists():
            with open(learning_file) as f:
                self.learning = json.load(f)
        
        logger.info("database_loaded", 
                   templates=len(self.templates),
                   analyses=len(self.analyses))
    
    def _save(self):
        """Persist data to disk"""
        with open(self.storage_path / "templates.json", "w") as f:
            json.dump(self.templates, f, indent=2, default=str)
        
        with open(self.storage_path / "analyses.json", "w") as f:
            json.dump(self.analyses, f, indent=2, default=str)
        
        with open(self.storage_path / "agent_memory.json", "w") as f:
            json.dump(self.agent_memory, f, indent=2, default=str)
        
        with open(self.storage_path / "learning.json", "w") as f:
            json.dump(self.learning, f, indent=2, default=str)


# GraphQL Schema Types
DOCUMENT_TYPE_ENUM = """
enum DocumentType {
    PAN_CARD
    AADHAR_CARD
    PASSPORT
    DRIVERS_LICENSE
    BANK_STATEMENT
    CUSTOM_TEMPLATE
    UNKNOWN
}
"""

APPROVAL_STATUS_ENUM = """
enum ApprovalStatus {
    APPROVED
    REJECTED
    PENDING_REVIEW
}
"""


@dataclass
class TemplateRecord:
    """Template record for GraphQL"""
    id: str
    name: str
    document_type: str
    features: dict
    created_at: str
    updated_at: str
    version: int
    is_active: bool
    user_id: str


@dataclass
class AnalysisRecord:
    """Analysis record for GraphQL"""
    id: str
    document_id: str
    template_id: Optional[str]
    document_type: str
    status: str
    morph_score: float
    score_components: dict
    scanner_result: dict
    layout_result: dict
    ocr_result: dict
    tamper_result: dict
    signature_result: dict
    fusion_result: dict
    analyzed_at: str
    processing_time_ms: int


class GraphQLService:
    """
    GraphQL-like API for document forgery detection
    """
    
    def __init__(self, storage_path: str = "./data/db"):
        self.db = InMemoryDB(storage_path)
    
    # Template Operations
    def create_template(
        self,
        name: str,
        document_type: str,
        features: dict,
        user_id: str = "default",
    ) -> TemplateRecord:
        """Create a new template"""
        
        template_id = str(uuid.uuid4())
        
        template = {
            "id": template_id,
            "name": name,
            "document_type": document_type,
            "features": features,
            "created_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
            "version": 1,
            "is_active": True,
            "user_id": user_id,
        }
        
        self.db.templates[template_id] = template
        self.db._save()
        
        return TemplateRecord(**template)
    
    def get_template(self, template_id: str) -> Optional[TemplateRecord]:
        """Get template by ID"""
        template = self.db.templates.get(template_id)
        return TemplateRecord(**template) if template else None
    
    def list_templates(
        self,
        document_type: Optional[str] = None,
        is_active: Optional[bool] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> List[TemplateRecord]:
        """List templates with filters"""
        
        results = []
        
        for template in self.db.templates.values():
            if document_type and template["document_type"] != document_type:
                continue
            if is_active is not None and template["is_active"] != is_active:
                continue
            results.append(TemplateRecord(**template))
        
        return results[offset:offset + limit]
    
    def update_template(self, template_id: str, updates: dict) -> Optional[TemplateRecord]:
        """Update template"""
        
        if template_id not in self.db.templates:
            return None
        
        template = self.db.templates[template_id]
        template.update(updates)
        template["updated_at"] = datetime.utcnow().isoformat()
        template["version"] += 1
        
        self.db._save()
        
        return TemplateRecord(**template)
    
    def delete_template(self, template_id: str) -> bool:
        """Soft delete template"""
        
        if template_id in self.db.templates:
            self.db.templates[template_id]["is_active"] = False
            self.db.templates[template_id]["updated_at"] = datetime.utcnow().isoformat()
            self.db._save()
            return True
        
        return False
    
    # Analysis Operations
    def create_analysis(self, analysis_data: dict) -> AnalysisRecord:
        """Create a new analysis record"""
        
        analysis_id = str(uuid.uuid4())
        
        analysis = {
            "id": analysis_id,
            "document_id": analysis_data.get("document_id", ""),
            "template_id": analysis_data.get("template_id"),
            "document_type": analysis_data.get("document_type", "UNKNOWN"),
            "status": analysis_data.get("status", "PENDING_REVIEW"),
            "morph_score": analysis_data.get("morph_score", 0.0),
            "score_components": analysis_data.get("score_components", {}),
            "scanner_result": analysis_data.get("scanner_result", {}),
            "layout_result": analysis_data.get("layout_result", {}),
            "ocr_result": analysis_data.get("ocr_result", {}),
            "tamper_result": analysis_data.get("tamper_result", {}),
            "signature_result": analysis_data.get("signature_result", {}),
            "fusion_result": analysis_data.get("fusion_result", {}),
            "analyzed_at": datetime.utcnow().isoformat(),
            "processing_time_ms": analysis_data.get("processing_time_ms", 0),
        }
        
        self.db.analyses[analysis_id] = analysis
        self.db._save()
        
        return AnalysisRecord(**analysis)
    
    def get_analysis(self, analysis_id: str) -> Optional[AnalysisRecord]:
        """Get analysis by ID"""
        analysis = self.db.analyses.get(analysis_id)
        return AnalysisRecord(**analysis) if analysis else None
    
    def list_analyses(
        self,
        document_id: Optional[str] = None,
        document_type: Optional[str] = None,
        status: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[AnalysisRecord]:
        """List analyses with filters"""
        
        results = []
        
        for analysis in self.db.analyses.values():
            if document_id and analysis["document_id"] != document_id:
                continue
            if document_type and analysis["document_type"] != document_type:
                continue
            if status and analysis["status"] != status:
                continue
            
            if date_from or date_to:
                analyzed_at = datetime.fromisoformat(analysis["analyzed_at"])
                if date_from and analyzed_at < date_from:
                    continue
                if date_to and analyzed_at > date_to:
                    continue
            
            results.append(AnalysisRecord(**analysis))
        
        # Sort by date descending
        results.sort(key=lambda x: x.analyzed_at, reverse=True)
        
        return results[offset:offset + limit]
    
    # Agent Memory Operations
    def store_agent_memory(
        self,
        agent_id: str,
        memory_type: str,
        memory_key: str,
        content: dict,
        importance: float = 0.5,
    ):
        """Store agent memory"""
        
        memory_id = str(uuid.uuid4())
        
        memory = {
            "id": memory_id,
            "agent_id": agent_id,
            "memory_type": memory_type,  # SHORT_TERM, LONG_TERM, EPISODIC, SEMANTIC
            "memory_key": memory_key,
            "content": content,
            "importance_score": importance,
            "created_at": datetime.utcnow().isoformat(),
            "expires_at": (datetime.utcnow() + timedelta(days=30)).isoformat(),
        }
        
        self.db.agent_memory[memory_id] = memory
        self.db._save()
    
    def get_agent_memory(
        self,
        agent_id: str,
        memory_type: Optional[str] = None,
    ) -> List[dict]:
        """Get agent memory"""
        
        results = []
        
        for memory in self.db.agent_memory.values():
            if memory["agent_id"] != agent_id:
                continue
            if memory_type and memory["memory_type"] != memory_type:
                continue
            
            # Check expiration
            expires_at = datetime.fromisoformat(memory["expires_at"])
            if expires_at < datetime.utcnow():
                continue
            
            results.append(memory)
        
        return sorted(results, key=lambda x: x["importance_score"], reverse=True)
    
    # Agent Learning Operations
    def record_learning(
        self,
        pattern: str,
        success: bool,
        confidence_adjustment: float = 0.0,
    ):
        """Record learning from analysis"""
        
        pattern_hash = hashlib.md5(pattern.encode()).hexdigest()
        
        if pattern_hash in self.db.learning:
            learning = self.db.learning[pattern_hash]
            if success:
                learning["success_count"] += 1
            else:
                learning["failure_count"] += 1
            learning["confidence_adjustment"] += confidence_adjustment
            learning["last_updated"] = datetime.utcnow().isoformat()
        else:
            self.db.learning[pattern_hash] = {
                "id": pattern_hash,
                "pattern": pattern,
                "success_count": 1 if success else 0,
                "failure_count": 0 if success else 1,
                "confidence_adjustment": confidence_adjustment,
                "last_updated": datetime.utcnow().isoformat(),
            }
        
        self.db._save()
    
    def get_popular_patterns(self, days: int = 30) -> List[dict]:
        """Get most successful patterns"""
        
        patterns = list(self.db.learning.values())
        
        # Filter by recent
        cutoff = datetime.utcnow() - timedelta(days=days)
        recent = [
            p for p in patterns 
            if datetime.fromisoformat(p["last_updated"]) > cutoff
        ]
        
        # Sort by success rate
        for p in recent:
            total = p["success_count"] + p["failure_count"]
            p["success_rate"] = p["success_count"] / total if total > 0 else 0
        
        return sorted(recent, key=lambda x: x["success_rate"], reverse=True)[:10]
    
    # Statistics
    def get_system_stats(self) -> dict:
        """Get system statistics"""
        
        total_templates = len([t for t in self.db.templates.values() if t["is_active"]])
        total_analyses = len(self.db.analyses)
        
        status_counts = {}
        type_counts = {}
        
        for analysis in self.db.analyses.values():
            status = analysis["status"]
            status_counts[status] = status_counts.get(status, 0) + 1
            
            doc_type = analysis["document_type"]
            type_counts[doc_type] = type_counts.get(doc_type, 0) + 1
        
        avg_processing_time = 0
        if total_analyses > 0:
            avg_processing_time = sum(
                a["processing_time_ms"] for a in self.db.analyses.values()
            ) / total_analyses
        
        return {
            "total_templates": total_templates,
            "total_analyses": total_analyses,
            "status_distribution": status_counts,
            "document_type_distribution": type_counts,
            "avg_processing_time_ms": avg_processing_time,
            "agent_patterns_learned": len(self.db.learning),
        }
