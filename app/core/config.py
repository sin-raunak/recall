# config.py

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

APP_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    # LLM provider
    OPENAI_API_KEY: str
    EXTRACTION_MODEL: str = "gpt-4o-mini"
    REASONING_MODEL: str = "gpt-4o-mini"

    # Vector store
    QDRANT_PORT: int = 6333
    QDRANT_HOST: str = "localhost"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    VECTOR_SIZE: int = 1536

    # Semantic threshold
    SIMILARITY_THRESHOLD: float = 0.75

    # Prompts filepath
    PROMPTS_DIR: Path = APP_DIR / "prompts"

    # Pydanticv2 config using SettingsConfigDict
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    def load_prompt(self, prompt_ver: str) -> str:
        """Centralised helper to load prompts"""
        filepath = self.PROMPTS_DIR / f"{prompt_ver}.txt"
        if not filepath.exists():
            raise FileNotFoundError(f"Prompt file missing: {filepath}")
        return filepath.read_text(encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    """Returns a cached instance of the settings object"""
    return Settings()  # pyright: ignore[reportCallIssue]
