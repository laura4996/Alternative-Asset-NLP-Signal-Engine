"""Global application settings loaded from environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Single source of truth for all AAIP configuration."""

    model_config = SettingsConfigDict(
        env_prefix="AAIP_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        frozen=True,
        extra="ignore",
    )

    app_name: str = "Alternative Asset Intelligence Platform"
    debug: bool = False
    secret_key: str = "change-me"  # noqa: S105

    host: str = "0.0.0.0"  # noqa: S104
    port: int = 8000
    workers: int = 4

    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "text"
    log_file: str = "logs/aaip.log"

    database_url: str = "sqlite+aiosqlite:///./aaip.db"
    database_echo: bool = False
    database_pool_size: int = 20
    database_max_overflow: int = 10

    llm_provider: str = "openai"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o"
    llm_temperature: float = 0.3
    llm_max_tokens: int = 4096
    llm_base_url: str = ""

    connector_timeout: int = 30
    connector_max_retries: int = 3
    connector_rate_limit: int = 10

    @property
    def log_path(self) -> Path:
        return Path(self.log_file)


settings = Settings()
