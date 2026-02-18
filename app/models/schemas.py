"""
Pydantic Schemas for Request/Response Models
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="Search query")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of results")
    category_filter: Optional[str] = Field(default=None, description="Filter by category")
    min_score: float = Field(default=0.1, ge=0.0, le=1.0, description="Minimum similarity score")


class SearchResult(BaseModel):
    id: int
    title: str
    summary: str
    category: str
    subcategory: Optional[str]
    tags: List[str]
    similarity_score: float
    relevance_rank: int
    word_count: int
    source: Optional[str]
    highlight_snippet: str


class ThinkingStep(BaseModel):
    step_id: int
    step_name: str
    description: str
    status: str  # "processing", "complete", "error"
    duration_ms: Optional[float]
    metadata: Optional[Dict[str, Any]]


class SearchResponse(BaseModel):
    query: str
    enhanced_query: str
    results: List[SearchResult]
    total_results: int
    search_time_ms: float
    thinking_steps: List[ThinkingStep]
    query_suggestions: List[str]
    category_distribution: Dict[str, int]
    avg_similarity: float
    max_similarity: float


class QuerySuggestionRequest(BaseModel):
    partial_query: str = Field(..., min_length=1)
    max_suggestions: int = Field(default=5, ge=1, le=10)


class QuerySuggestionResponse(BaseModel):
    suggestions: List[str]
    enhanced_queries: List[str]


class DocumentCreate(BaseModel):
    title: str
    content: str
    summary: Optional[str] = None
    category: str
    subcategory: Optional[str] = None
    tags: List[str] = []
    source: Optional[str] = None


class DocumentResponse(BaseModel):
    id: int
    title: str
    summary: Optional[str]
    category: str
    subcategory: Optional[str]
    tags: List[str]
    word_count: int
    created_at: datetime

    class Config:
        from_attributes = True


class CorpusStats(BaseModel):
    total_documents: int
    total_categories: int
    categories: Dict[str, int]
    avg_word_count: float
    embedding_model: str
    corpus_domain: str


class HealthResponse(BaseModel):
    status: str
    version: str
    corpus_loaded: bool
    total_documents: int
    embedding_model: str
