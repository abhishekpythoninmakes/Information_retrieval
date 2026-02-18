"""
Database Models
"""
import json
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, Boolean, LargeBinary
from sqlalchemy import func

from app.core.database import Base


class Document(Base):
    """Represents a document in the corpus."""
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(500), nullable=False, index=True)
    content = Column(Text, nullable=False)
    summary = Column(Text, nullable=True)
    category = Column(String(200), nullable=True, index=True)
    subcategory = Column(String(200), nullable=True)
    tags = Column(Text, nullable=True)          # JSON list stored as text
    source = Column(String(500), nullable=True)
    embedding = Column(Text, nullable=True)     # JSON list of floats
    embedding_model = Column(String(200), nullable=True)
    word_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)

    def get_tags(self):
        if self.tags:
            return json.loads(self.tags)
        return []

    def get_embedding(self):
        if self.embedding:
            return json.loads(self.embedding)
        return None

    def set_embedding(self, embedding_list):
        self.embedding = json.dumps(embedding_list)

    def set_tags(self, tags_list):
        self.tags = json.dumps(tags_list)


class QueryLog(Base):
    """Logs user queries for analytics."""
    __tablename__ = "query_logs"

    id = Column(Integer, primary_key=True, index=True)
    original_query = Column(String(1000), nullable=False)
    enhanced_query = Column(String(1000), nullable=True)
    results_count = Column(Integer, default=0)
    top_score = Column(Float, default=0.0)
    avg_score = Column(Float, default=0.0)
    response_time_ms = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)


class EmbeddingCache(Base):
    """Cache for query embeddings."""
    __tablename__ = "embedding_cache"

    id = Column(Integer, primary_key=True, index=True)
    query_hash = Column(String(64), unique=True, index=True)
    query_text = Column(String(1000), nullable=False)
    embedding = Column(Text, nullable=False)   # JSON
    model_name = Column(String(200), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    hit_count = Column(Integer, default=0)
