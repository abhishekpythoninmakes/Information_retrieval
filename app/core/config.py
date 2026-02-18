"""
Application Configuration Settings
"""
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # App
    APP_NAME: str = "Domain IR System"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/ir_system.db"

    # Model
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384

    # Search
    TOP_K_RESULTS: int = 10
    MIN_SIMILARITY_SCORE: float = 0.1
    MAX_QUERY_SUGGESTIONS: int = 5

    # Corpus
    CORPUS_DOMAIN: str = "Artificial Intelligence & Machine Learning"

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
