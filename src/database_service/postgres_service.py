"""
PostgreSQL Database Layer for Document Forgery Detection

Provides:
- Template storage with features
- Analysis history tracking
- Agent memory system
- Vector embeddings support (pgvector)
"""

import uuid
import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict
import hashlib

from sqlalchemy import create_engine, Column, String, DateTime, JSON, Float, Integer, Boolean, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.dialects.postgresql import UUID, JSONB, VECTOR
from sqlalchemy import select, insert, update, delete

from src.common.core.logging import get_logger
from src.common.core.config import get_config

logger = get_logger(__name__)

Base = declarative_base()


# ============== Database Models ==============

class Template(Base):
    """Template storage with extracted features"""
    __tablename__ = "templates"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_type = Column(String(100), nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Feature storage (JSONB for flexibility)
    features = Column(JSONB, nullable=False)
    
    # Pre-computed embeddings for similarity search
    embedding = Column(JSONB, nullable=True)  # Store as JSON list
    
    # Metadata
    sample_count = Column(Integer, default=1)
    image_hash = Column(String(64), nullable=True)
    is_active = Column(Boolean, default=True)
    
    # Relationships
    analyses = relationship("Analysis", back_populates="template")


class Analysis(Base):
    """Analysis results storage"""
    __tablename__ = "analyses"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    template_id = Column(UUID(as_uuid=True), ForeignKey("templates.id"), nullable=True)
    
    document_id = Column(String(200), index=True)
    document_type = Column(String(100), index=True)
    
    # Decision
    decision = Column(String(20), nullable=False)  # APPROVED, REJECTED, NEEDS_REVIEW
    confidence = Column(Float, default=0.0)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    processing_time_ms = Column(Integer, nullable=True)
    
    # Detailed results (JSONB)
    morph_score = Column(JSONB, nullable=True)
    scanner_result = Column(JSONB, nullable=True)
    layout_result = Column(JSONB, nullable=True)
    ocr_result = Column(JSONB, nullable=True)
    tamper_result = Column(JSONB, nullable=True)
    signature_result = Column(JSONB, nullable=True)
    fusion_result = Column(JSONB, nullable=True)
    
    # Anomalies and explanations
    anomalies = Column(JSONB, default=list)
    explanation = Column(Text, nullable=True)
    cognitive_analysis = Column(JSONB, nullable=True)
    
    # Status
    status = Column(String(20), default="completed")
    
    # Relationships
    template = relationship("Template", back_populates="analyses")


class AgentMemory(Base):
    """Agent memory for learning"""
    __tablename__ = "agent_memory"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(String(100), index=True)
    
    # Memory data
    memory_type = Column(String(50), nullable=False)  # interaction, learning, pattern
    data = Column(JSONB, nullable=False)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relevance scores
    importance = Column(Float, default=0.5)
    access_count = Column(Integer, default=0)


class UserFeedback(Base):
    """User feedback for learning"""
    __tablename__ = "user_feedback"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    analysis_id = Column(UUID(as_uuid=True), ForeignKey("analyses.id"))
    
    # Feedback
    correct = Column(Boolean, nullable=False)
    user_decision = Column(String(20), nullable=True)
    comments = Column(Text, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)


# ============== Database Service ==============

class PostgresDBService:
    """PostgreSQL database service for DocCheck"""
    
    def __init__(self):
        config = get_config()
        self.db_config = config.database
        
        # Create engine
        self.engine = create_async_engine(
            self.db_config.url,
            echo=False,
            pool_size=10,
            max_overflow=20,
        )
        
        self.async_session = sessionmaker(
            self.engine, 
            class_=AsyncSession, 
            expire_on_commit=False
        )
        
        logger.info("postgresql_db_initialized", 
                   host=self.db_config.host,
                   database=self.db_config.name)
    
    async def init_db(self):
        """Initialize database tables"""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("database_tables_created")
    
    # ============== Template Operations ==============
    
    async def create_template(self, document_type: str, features: dict, 
                             embedding: list = None, sample_count: int = 1) -> Template:
        """Create a new template"""
        async with self.async_session() as session:
            template = Template(
                document_type=document_type,
                features=features,
                embedding=embedding,
                sample_count=sample_count,
            )
            session.add(template)
            await session.commit()
            await session.refresh(template)
            
            logger.info("template_created", 
                       document_type=document_type,
                       template_id=str(template.id))
            return template
    
    async def get_template(self, document_type: str) -> Optional[Template]:
        """Get template by document type"""
        async with self.async_session() as session:
            result = await session.execute(
                select(Template).where(
                    Template.document_type == document_type,
                    Template.is_active == True
                )
            )
            return result.scalar_one_or_none()
    
    async def get_all_templates(self) -> List[Template]:
        """Get all active templates"""
        async with self.async_session() as session:
            result = await session.execute(
                select(Template).where(Template.is_active == True)
            )
            return list(result.scalars().all())
    
    async def update_template(self, template_id: uuid.UUID, **kwargs) -> Template:
        """Update template"""
        async with self.async_session() as session:
            result = await session.execute(
                select(Template).where(Template.id == template_id)
            )
            template = result.scalar_one_or_none()
            
            for key, value in kwargs.items():
                if hasattr(template, key):
                    setattr(template, key, value)
            
            await session.commit()
            await session.refresh(template)
            return template
    
    async def delete_template(self, template_id: uuid.UUID):
        """Soft delete template"""
        async with self.async_session() as session:
            result = await session.execute(
                select(Template).where(Template.id == template_id)
            )
            template = result.scalar_one_or_none()
            if template:
                template.is_active = False
                await session.commit()
    
    # ============== Analysis Operations ==============
    
    async def create_analysis(self, analysis_data: dict) -> Analysis:
        """Create a new analysis record"""
        async with self.async_session() as session:
            analysis = Analysis(**analysis_data)
            session.add(analysis)
            await session.commit()
            await session.refresh(analysis)
            
            logger.info("analysis_created",
                       analysis_id=str(analysis.id),
                       decision=analysis.decision)
            return analysis
    
    async def get_analysis(self, analysis_id: uuid.UUID) -> Optional[Analysis]:
        """Get analysis by ID"""
        async with self.async_session() as session:
            result = await session.execute(
                select(Analysis).where(Analysis.id == analysis_id)
            )
            return result.scalar_one_or_none()
    
    async def get_analyses(self, document_type: str = None, 
                          decision: str = None,
                          limit: int = 50, offset: int = 0) -> List[Analysis]:
        """Get analyses with filters"""
        async with self.async_session() as session:
            query = select(Analysis)
            
            if document_type:
                query = query.where(Analysis.document_type == document_type)
            if decision:
                query = query.where(Analysis.decision == decision)
            
            query = query.order_by(Analysis.created_at.desc())
            query = query.offset(offset).limit(limit)
            
            result = await session.execute(query)
            return list(result.scalars().all())
    
    async def get_template_analyses(self, template_id: uuid.UUID) -> List[Analysis]:
        """Get all analyses for a template"""
        async with self.async_session() as session:
            result = await session.execute(
                select(Analysis).where(Analysis.template_id == template_id)
            )
            return list(result.scalars().all())
    
    # ============== Agent Memory Operations ==============
    
    async def store_memory(self, session_id: str, memory_type: str, 
                          data: dict, importance: float = 0.5) -> AgentMemory:
        """Store agent memory"""
        async with self.async_session() as session:
            memory = AgentMemory(
                session_id=session_id,
                memory_type=memory_type,
                data=data,
                importance=importance
            )
            session.add(memory)
            await session.commit()
            await session.refresh(memory)
            return memory
    
    async def get_memories(self, session_id: str = None, 
                          memory_type: str = None,
                          limit: int = 100) -> List[AgentMemory]:
        """Get agent memories"""
        async with self.async_session() as session:
            query = select(AgentMemory)
            
            if session_id:
                query = query.where(AgentMemory.session_id == session_id)
            if memory_type:
                query = query.where(AgentMemory.memory_type == memory_type)
            
            query = query.order_by(AgentMemory.importance.desc()).limit(limit)
            
            result = await session.execute(query)
            return list(result.scalars().all())
    
    # ============== User Feedback ==============
    
    async def add_feedback(self, analysis_id: uuid.UUID, correct: bool,
                          user_decision: str = None, comments: str = None) -> UserFeedback:
        """Add user feedback"""
        async with self.async_session() as session:
            feedback = UserFeedback(
                analysis_id=analysis_id,
                correct=correct,
                user_decision=user_decision,
                comments=comments
            )
            session.add(feedback)
            await session.commit()
            await session.refresh(feedback)
            return feedback
    
    # ============== Statistics ==============
    
    async def get_stats(self) -> dict:
        """Get database statistics"""
        async with self.async_session() as session:
            # Count templates
            template_result = await session.execute(
                select(Template).where(Template.is_active == True)
            )
            template_count = len(list(template_result.scalars().all()))
            
            # Count analyses
            analysis_result = await session.execute(select(Analysis))
            analysis_count = len(list(analysis_result.scalars().all()))
            
            # Decisions breakdown
            approved_result = await session.execute(
                select(Analysis).where(Analysis.decision == "APPROVED")
            )
            rejected_result = await session.execute(
                select(Analysis).where(Analysis.decision == "REJECTED")
            )
            review_result = await session.execute(
                select(Analysis).where(Analysis.decision == "NEEDS_REVIEW")
            )
            
            return {
                "total_templates": template_count,
                "total_analyses": analysis_count,
                "approved": len(list(approved_result.scalars().all())),
                "rejected": len(list(rejected_result.scalars().all())),
                "needs_review": len(list(review_result.scalars().all())),
            }


# ============== Sync Version for Migrations ==============

class SyncPostgresDBService:
    """Synchronous PostgreSQL service for migrations"""
    
    def __init__(self):
        config = get_config()
        self.db_config = config.database
        
        self.engine = create_engine(
            self.db_config.sync_url,
            echo=False,
            pool_size=5,
        )
        
        self.Session = sessionmaker(bind=self.engine)
    
    def create_tables(self):
        """Create all tables"""
        Base.metadata.create_all(self.engine)
        print("✅ Database tables created successfully!")
    
    def drop_tables(self):
        """Drop all tables"""
        Base.metadata.drop_all(self.engine)
        print("⚠️  Database tables dropped!")


# ============== Setup Functions ==============

async def setup_database():
    """Setup database and return service"""
    service = PostgresDBService()
    await service.init_db()
    return service


def setup_database_sync():
    """Setup database synchronously"""
    service = SyncPostgresDBService()
    service.create_tables()
    return service


if __name__ == "__main__":
    # Run migrations
    setup_database_sync()
