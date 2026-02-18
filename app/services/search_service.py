"""
Search Service - Core IR retrieval engine with ranking
"""
import json
import time
import logging
import re
from typing import List, Tuple, Dict, Any
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.models.db_models import Document, QueryLog
from app.models.schemas import SearchResult, ThinkingStep, SearchResponse
from app.services.embedding_service import embedding_service
from app.services.query_intelligence import query_intelligence
from app.core.config import settings

logger = logging.getLogger(__name__)


def _create_thinking_step(
    step_id: int,
    name: str,
    description: str,
    status: str = "complete",
    duration_ms: float = None,
    metadata: Dict = None,
) -> ThinkingStep:
    return ThinkingStep(
        step_id=step_id,
        step_name=name,
        description=description,
        status=status,
        duration_ms=duration_ms,
        metadata=metadata or {},
    )


def _generate_highlight(content: str, query: str, max_length: int = 250) -> str:
    """Generate a relevant snippet from the document content."""
    query_words = set(query.lower().split())
    sentences = re.split(r'(?<=[.!?])\s+', content)

    best_sentence = ""
    best_score = -1

    for sentence in sentences:
        score = sum(1 for w in query_words if w in sentence.lower())
        if score > best_score:
            best_score = score
            best_sentence = sentence

    if not best_sentence:
        best_sentence = content

    snippet = best_sentence.strip()
    if len(snippet) > max_length:
        snippet = snippet[:max_length] + "..."

    return snippet


class SearchService:
    """Core IR search service implementing vector-based semantic search."""

    async def search(
        self,
        query: str,
        db: AsyncSession,
        top_k: int = 10,
        category_filter: str = None,
        min_score: float = 0.1,
    ) -> SearchResponse:
        """
        Full search pipeline with thinking steps.
        Returns ranked results with relevance metrics.
        """
        overall_start = time.time()
        thinking_steps: List[ThinkingStep] = []
        step_id = 1

        # ── Step 1: Query Reception ──────────────────────────────────────────
        t0 = time.time()
        thinking_steps.append(_create_thinking_step(
            step_id, "Query Reception",
            f"Received query: '{query}' | Requested results: {top_k}",
            duration_ms=round((time.time() - t0) * 1000, 2),
        ))
        step_id += 1

        # ── Step 2: Query Enhancement ────────────────────────────────────────
        t0 = time.time()
        enhanced_query, enhancement_notes = query_intelligence.enhance_query(query)
        suggestions = query_intelligence.generate_suggestions(query)
        thinking_steps.append(_create_thinking_step(
            step_id, "Query Enhancement",
            f"Enhanced query using domain knowledge. {enhancement_notes[0] if enhancement_notes else ''}",
            duration_ms=round((time.time() - t0) * 1000, 2),
            metadata={"notes": enhancement_notes, "enhanced": enhanced_query},
        ))
        step_id += 1

        # ── Step 3: Embedding Generation ─────────────────────────────────────
        t0 = time.time()
        query_embedding = embedding_service.encode_single(enhanced_query)
        query_emb_np = np.array(query_embedding)
        duration_embed = round((time.time() - t0) * 1000, 2)
        thinking_steps.append(_create_thinking_step(
            step_id, "Vector Embedding",
            f"Encoded query into {len(query_embedding)}-dimensional semantic vector using {settings.EMBEDDING_MODEL}",
            duration_ms=duration_embed,
            metadata={"model": settings.EMBEDDING_MODEL, "dim": len(query_embedding)},
        ))
        step_id += 1

        # ── Step 4: Corpus Retrieval ──────────────────────────────────────────
        t0 = time.time()
        stmt = select(Document).where(Document.is_active == True)
        if category_filter:
            stmt = stmt.where(Document.category == category_filter)
        result = await db.execute(stmt)
        all_docs = result.scalars().all()

        corpus_count = len(all_docs)
        thinking_steps.append(_create_thinking_step(
            step_id, "Corpus Retrieval",
            f"Loaded {corpus_count} documents from SQLite vector store{f' (filtered by category: {category_filter})' if category_filter else ''}",
            duration_ms=round((time.time() - t0) * 1000, 2),
            metadata={"corpus_size": corpus_count, "filter": category_filter},
        ))
        step_id += 1

        # ── Step 5: Similarity Computation ───────────────────────────────────
        t0 = time.time()
        doc_embeddings = []
        valid_docs = []
        for doc in all_docs:
            emb = doc.get_embedding()
            if emb is not None:
                doc_embeddings.append(emb)
                valid_docs.append(doc)

        if not doc_embeddings:
            thinking_steps.append(_create_thinking_step(
                step_id, "Similarity Computation",
                "No embeddings found in corpus.",
                status="error",
            ))
            return SearchResponse(
                query=query, enhanced_query=enhanced_query,
                results=[], total_results=0, search_time_ms=0,
                thinking_steps=thinking_steps, query_suggestions=suggestions,
                category_distribution={}, avg_similarity=0, max_similarity=0,
            )

        doc_embs_np = np.array(doc_embeddings)
        similarities = embedding_service.cosine_similarity(query_emb_np, doc_embs_np)

        # Handle single-doc edge case
        if similarities.ndim == 0:
            similarities = np.array([float(similarities)])

        sim_duration = round((time.time() - t0) * 1000, 2)
        thinking_steps.append(_create_thinking_step(
            step_id, "Similarity Computation",
            f"Computed cosine similarity between query vector and {len(valid_docs)} document embeddings",
            duration_ms=sim_duration,
            metadata={"method": "cosine similarity", "documents_scored": len(valid_docs)},
        ))
        step_id += 1

        # ── Step 6: Ranking ───────────────────────────────────────────────────
        t0 = time.time()
        indexed_scores = list(enumerate(similarities))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        filtered = [(i, s) for i, s in indexed_scores if float(s) >= min_score]
        top_results = filtered[:top_k]

        max_sim = float(max(similarities)) if len(similarities) > 0 else 0.0
        avg_sim = float(np.mean(similarities)) if len(similarities) > 0 else 0.0

        thinking_steps.append(_create_thinking_step(
            step_id, "Result Ranking",
            f"Ranked {len(filtered)} relevant results (score ≥ {min_score}). Top score: {max_sim:.4f}",
            duration_ms=round((time.time() - t0) * 1000, 2),
            metadata={
                "total_above_threshold": len(filtered),
                "top_k": top_k,
                "max_similarity": round(max_sim, 4),
                "avg_similarity": round(avg_sim, 4),
            },
        ))
        step_id += 1

        # ── Step 7: Result Formatting ─────────────────────────────────────────
        t0 = time.time()
        search_results: List[SearchResult] = []
        category_dist: Dict[str, int] = {}

        for rank, (doc_idx, score) in enumerate(top_results, 1):
            doc = valid_docs[doc_idx]
            tags = doc.get_tags()
            snippet = _generate_highlight(doc.content, enhanced_query)

            search_results.append(SearchResult(
                id=doc.id,
                title=doc.title,
                summary=doc.summary or "",
                category=doc.category or "General",
                subcategory=doc.subcategory,
                tags=tags,
                similarity_score=round(float(score), 6),
                relevance_rank=rank,
                word_count=doc.word_count,
                source=doc.source,
                highlight_snippet=snippet,
            ))

            cat = doc.category or "General"
            category_dist[cat] = category_dist.get(cat, 0) + 1

        thinking_steps.append(_create_thinking_step(
            step_id, "Result Formatting",
            f"Formatted {len(search_results)} results with highlights, tags, and relevance scores",
            duration_ms=round((time.time() - t0) * 1000, 2),
        ))

        # ── Log query ────────────────────────────────────────────────────────
        total_ms = round((time.time() - overall_start) * 1000, 2)
        try:
            log = QueryLog(
                original_query=query,
                enhanced_query=enhanced_query,
                results_count=len(search_results),
                top_score=max_sim,
                avg_score=avg_sim,
                response_time_ms=total_ms,
            )
            db.add(log)
            await db.commit()
        except Exception as e:
            logger.warning(f"Failed to log query: {e}")

        return SearchResponse(
            query=query,
            enhanced_query=enhanced_query,
            results=search_results,
            total_results=len(search_results),
            search_time_ms=total_ms,
            thinking_steps=thinking_steps,
            query_suggestions=suggestions,
            category_distribution=category_dist,
            avg_similarity=round(avg_sim, 4),
            max_similarity=round(max_sim, 4),
        )


search_service = SearchService()
