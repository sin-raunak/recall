# config.py

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM provider
    OPENAI_API_KEY: str
    EXTRACTION_MODEL: str = "gpt-4o-mini"

    # Pydanticv2 config using SettingsConfigDict
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Returns a cached instance of the settings object"""
    return Settings()  # pyright: ignore[reportCallIssue]
