"""Type-safe settings loader: YAML + environment variables."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProjectSection(BaseModel):
    name: str
    version: str


class PathsSection(BaseModel):
    data_raw: str
    data_processed: str
    models: str
    logs: str


class TradingSection(BaseModel):
    primary_symbol: str
    symbols: list[str]
    timeframes: list[str]


class MT5Section(BaseSettings):
    """MT5 settings: credentials from env, network params from YAML."""
    model_config = SettingsConfigDict(env_prefix="MT5_", extra="ignore")

    login: int = Field(...)
    password: str = Field(...)
    server: str = Field(...)
    connection_timeout_ms: int = 60000
    retry_attempts: int = 3
    retry_delay_sec: int = 2


class DataCollectionSection(BaseModel):
    history_years: int
    batch_size: int
    default_start_year: int


class DatabaseSection(BaseModel):
    url: str
    echo: bool = False


class LoggingSection(BaseModel):
    level: str = "INFO"
    rotation: str = "10 MB"
    retention: str = "30 days"


class Settings(BaseModel):
    project: ProjectSection
    paths: PathsSection
    trading: TradingSection
    mt5: MT5Section
    data_collection: DataCollectionSection
    database: DatabaseSection
    logging: LoggingSection

    @field_validator("trading")
    @classmethod
    def primary_in_symbols(cls, v: TradingSection) -> TradingSection:
        if v.primary_symbol not in v.symbols:
            raise ValueError(f"primary_symbol {v.primary_symbol} not in symbols {v.symbols}")
        return v


def load_settings(yaml_path: Path | str = "config/settings.yaml") -> Settings:
    """Load settings from YAML + environment variables.

    MT5 credentials MUST come from env (MT5_LOGIN, MT5_PASSWORD, MT5_SERVER).
    YAML provides non-secret network params + all other config sections.
    """
    yaml_path = Path(yaml_path)
    with yaml_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    # Merge MT5 network params from YAML into env-loaded credentials
    mt5_yaml = raw.get("mt5", {})
    mt5_section = MT5Section(**mt5_yaml)
    raw["mt5"] = mt5_section.model_dump()

    return Settings(**raw)
