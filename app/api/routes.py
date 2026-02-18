"""
API Routes
"""
import logging
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Request, Query
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.core.database import get_db
from app.core.config import settings
from app.models.schemas import (
    SearchRequest, SearchResponse,
    QuerySuggestionRequest, QuerySuggestionResponse,
    CorpusStats, HealthResponse,
)
from app.models.db_models import Document
from app.services.search_service import search_service
from app.services.query_intelligence import query_intelligence
from app.services.corpus_service import CorpusService

logger = logging.getLogger(__name__)
router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


# ─── UI ──────────────────────────────────────────────────────────────────────

@router.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Main search interface."""
    return templates.TemplateResponse("index.html", {"request": request})


# ─── Search API ──────────────────────────────────────────────────────────────

@router.post("/api/search", response_model=SearchResponse)
async def search(
    req: SearchRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Main search endpoint. Returns ranked results with relevance metrics
    and step-by-step thinking process.
    """
    try:
        response = await search_service.search(
            query=req.query,
            db=db,
            top_k=req.top_k,
            category_filter=req.category_filter,
            min_score=req.min_score,
        )
        return response
    except Exception as e:
        logger.error(f"Search error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/search", response_model=SearchResponse)
async def search_get(
    q: str = Query(..., min_length=1),
    top_k: int = Query(default=10, ge=1, le=50),
    category: Optional[str] = Query(default=None),
    min_score: float = Query(default=0.1, ge=0.0, le=1.0),
    db: AsyncSession = Depends(get_db),
):
    """GET version of search endpoint."""
    try:
        response = await search_service.search(
            query=q,
            db=db,
            top_k=top_k,
            category_filter=category,
            min_score=min_score,
        )
        return response
    except Exception as e:
        logger.error(f"Search error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ─── Query Suggestions ───────────────────────────────────────────────────────

@router.get("/api/suggestions")
async def get_suggestions(
    q: str = Query(..., min_length=1),
    max: int = Query(default=5, ge=1, le=10),
):
    """Get query suggestions for partial input."""
    suggestions = query_intelligence.generate_suggestions(q, max)
    enhanced = query_intelligence.generate_enhanced_alternatives(q)
    return QuerySuggestionResponse(
        suggestions=suggestions,
        enhanced_queries=enhanced,
    )


# ─── Corpus Info ─────────────────────────────────────────────────────────────

@router.get("/api/corpus/stats", response_model=CorpusStats)
async def get_corpus_stats():
    """Get statistics about the loaded corpus."""
    svc = CorpusService()
    stats = await svc.get_stats()
    return CorpusStats(**stats)


@router.get("/api/corpus/categories")
async def get_categories(db: AsyncSession = Depends(get_db)):
    """Get all available categories."""
    result = await db.execute(
        select(Document.category, func.count(Document.id))
        .where(Document.is_active == True)
        .group_by(Document.category)
        .order_by(func.count(Document.id).desc())
    )
    rows = result.fetchall()
    return [{"category": row[0], "count": row[1]} for row in rows]


@router.get("/api/corpus/documents")
async def list_documents(
    skip: int = 0,
    limit: int = 20,
    category: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    """List documents in corpus."""
    stmt = select(Document).where(Document.is_active == True)
    if category:
        stmt = stmt.where(Document.category == category)
    stmt = stmt.offset(skip).limit(limit).order_by(Document.id)
    result = await db.execute(stmt)
    docs = result.scalars().all()

    return [
        {
            "id": d.id,
            "title": d.title,
            "summary": d.summary,
            "category": d.category,
            "subcategory": d.subcategory,
            "tags": d.get_tags(),
            "word_count": d.word_count,
        }
        for d in docs
    ]


# ─── Health ───────────────────────────────────────────────────────────────────

@router.get("/api/health", response_model=HealthResponse)
async def health_check(db: AsyncSession = Depends(get_db)):
    """Health check endpoint."""
    result = await db.execute(select(func.count(Document.id)))
    doc_count = result.scalar()

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        corpus_loaded=doc_count > 0,
        total_documents=doc_count,
        embedding_model=settings.EMBEDDING_MODEL,
    )
