"""
Embedding Service - Manages sentence transformer model and vector operations
"""
import json
import hashlib
import logging
import numpy as np
from typing import List, Optional
from sentence_transformers import SentenceTransformer
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.config import settings
from app.models.db_models import EmbeddingCache

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Manages text embeddings using SentenceTransformers."""

    _instance = None
    _model: Optional[SentenceTransformer] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load_model(self):
        """Load the sentence transformer model (lazy loading)."""
        if self._model is None:
            logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
            self._model = SentenceTransformer(settings.EMBEDDING_MODEL)
            logger.info("✅ Embedding model loaded")
        return self._model

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode texts into embeddings."""
        model = self.load_model()
        if isinstance(texts, str):
            texts = [texts]
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 10,
            normalize_embeddings=True,
        )
        return embeddings

    def encode_single(self, text: str) -> List[float]:
        """Encode a single text and return as list."""
        embedding = self.encode([text])[0]
        return embedding.tolist()

    def cosine_similarity(self, query_emb: np.ndarray, doc_embs: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between query and document embeddings."""
        # Both should be normalized already (normalize_embeddings=True)
        if query_emb.ndim == 1:
            query_emb = query_emb.reshape(1, -1)
        similarities = np.dot(doc_embs, query_emb.T).squeeze()
        return similarities

    def _hash_query(self, query: str) -> str:
        """Create a hash for query caching."""
        return hashlib.sha256(
            f"{query}:{settings.EMBEDDING_MODEL}".encode()
        ).hexdigest()

    async def encode_with_cache(
        self, query: str, db: AsyncSession
    ) -> List[float]:
        """Encode query with DB caching."""
        query_hash = self._hash_query(query)

        # Check cache
        result = await db.execute(
            select(EmbeddingCache).where(EmbeddingCache.query_hash == query_hash)
        )
        cached = result.scalar_one_or_none()

        if cached:
            cached.hit_count += 1
            await db.commit()
            return json.loads(cached.embedding)

        # Encode and cache
        embedding = self.encode_single(query)

        cache_entry = EmbeddingCache(
            query_hash=query_hash,
            query_text=query,
            embedding=json.dumps(embedding),
            model_name=settings.EMBEDDING_MODEL,
        )
        db.add(cache_entry)
        await db.commit()

        return embedding


embedding_service = EmbeddingService()
