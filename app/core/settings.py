"""Application settings loaded from environment variables and .env file."""

from __future__ import annotations

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration.

    Loads from environment variables and a `.env` file at the project root.
    Secret values use ``SecretStr`` so they are never logged or serialised
    by accident.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Environment ---
    APP_ENV: str = "development"

    # --- Database ---
    DATABASE_URL: str = "sqlite:///data/app.db"

    # --- Gemini ---
    GEMINI_API_KEY: SecretStr | None = None
    GEMINI_MODEL: str = "gemini-3.1-flash-lite"

    # --- Application API key (protects /v1 endpoints in later milestones) ---
    APP_API_KEY: SecretStr | None = None

    # --- Logging ---
    LOG_LEVEL: str = "INFO"

    @field_validator("LOG_LEVEL")
    @classmethod
    def _normalise_log_level(cls, v: str) -> str:
        return v.upper()


# Module-level singleton – import this where needed.
_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the cached settings instance (created on first call)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
