# Phase 1 — Project Skeleton + MT5 Data Collector — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build foundational project structure with MT5 connectivity and historical OHLCV data collection pipeline, producing Parquet files ready for feature engineering in Phase 2.

**Architecture:** Python 3.11 project under `C:\Trend following\` (already git-initialized). Pydantic-settings for type-safe config, SQLAlchemy 2.0 for state DB, MetaTrader5 official Python package for broker connection, Parquet for historical storage. All MT5-dependent code mockable for CI.

**Tech Stack:** Python 3.11 · MetaTrader5 (official) · pandas · pyarrow · SQLAlchemy 2.0 · pydantic-settings · pytest · loguru

**Reference Spec:** [docs/superpowers/specs/2026-05-20-trend-following-bot-design.md](../specs/2026-05-20-trend-following-bot-design.md)

---

## File Structure (created in this plan)

```
C:\Trend following\
├── pyproject.toml                    # deps, project metadata
├── .gitignore                        # python, data, secrets
├── README.md                         # quickstart
├── config/
│   ├── settings.yaml                 # symbols, timeframes, paths
│   └── secrets.env.example           # template (real .env in gitignore)
├── src/
│   ├── __init__.py
│   ├── config.py                     # pydantic Settings loader
│   ├── data/
│   │   ├── __init__.py
│   │   ├── mt5_connector.py          # MT5 connection wrapper
│   │   └── mt5_collector.py          # historical OHLCV downloader
│   └── utils/
│       ├── __init__.py
│       ├── logging.py                # loguru setup
│       └── db.py                     # SQLAlchemy engine + bar table
├── tests/
│   ├── __init__.py
│   ├── conftest.py                   # pytest fixtures
│   ├── test_config.py
│   ├── test_db.py
│   ├── test_mt5_connector.py         # mocked
│   └── test_mt5_collector.py         # mocked
├── scripts/
│   └── download_history.py           # CLI: python scripts/download_history.py
└── data/
    ├── raw/.gitkeep                  # parquet files land here
    └── .gitkeep
```

**Boundaries:**
- `config.py` — single source of truth for all settings, loaded from yaml + env
- `mt5_connector.py` — owns connection lifecycle (init/shutdown), nothing else
- `mt5_collector.py` — owns "fetch N bars of symbol@timeframe → DataFrame", uses connector
- `db.py` — owns SQLite schema + session factory, no business logic
- `download_history.py` — orchestrates connector + collector + parquet write

---

## Task 1: Project skeleton (pyproject.toml, gitignore, folders)

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `README.md`
- Create: `config/settings.yaml`
- Create: `config/secrets.env.example`
- Create: `src/__init__.py`
- Create: `src/data/__init__.py`
- Create: `src/utils/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- Create: `data/raw/.gitkeep`
- Create: `data/.gitkeep`

- [ ] **Step 1: Create `.gitignore`**

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
.venv/
venv/
.pytest_cache/
.mypy_cache/
.ruff_cache/

# Distribution
build/
dist/
*.egg-info/

# Data & models (never commit)
data/raw/*
data/processed/*
data/models/*
!data/**/.gitkeep

# Secrets
config/secrets.env
*.key
*.pem

# IDE
.vscode/
.idea/
*.swp

# OS
.DS_Store
Thumbs.db

# Logs
logs/
*.log
```

- [ ] **Step 2: Create `pyproject.toml`**

```toml
[project]
name = "trend-following-bot"
version = "0.1.0"
description = "AI trend-following trading bot for XAU/USD (Phase 1: skeleton + MT5 collector)"
requires-python = ">=3.11,<3.13"

dependencies = [
    "MetaTrader5>=5.0.45",
    "pandas>=2.2.0",
    "pyarrow>=15.0.0",
    "sqlalchemy>=2.0.30",
    "pydantic>=2.7.0",
    "pydantic-settings>=2.3.0",
    "pyyaml>=6.0.1",
    "loguru>=0.7.2",
    "click>=8.1.7",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2.0",
    "pytest-cov>=5.0.0",
    "pytest-mock>=3.14.0",
    "ruff>=0.4.0",
]

[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["."]
include = ["src*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
addopts = "-v --tb=short"

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "W", "I", "N", "UP", "B", "C4", "SIM"]
```

- [ ] **Step 3: Create `config/settings.yaml`**

```yaml
# Trend Following Bot — Settings
project:
  name: trend-following-bot
  version: 0.1.0

paths:
  data_raw: data/raw
  data_processed: data/processed
  models: data/models
  logs: logs

trading:
  primary_symbol: XAUUSD
  symbols:
    - XAUUSD
  timeframes:
    - M15  # primary
    - H1   # multi-tf context
    - H4   # higher-tf trend

mt5:
  connection_timeout_ms: 60000
  retry_attempts: 3
  retry_delay_sec: 2

data_collection:
  history_years: 5
  batch_size: 100000  # bars per fetch call
  default_start_year: 2021

database:
  url: sqlite:///data/state.db
  echo: false

logging:
  level: INFO
  rotation: 10 MB
  retention: 30 days
```

- [ ] **Step 4: Create `config/secrets.env.example`**

```bash
# Copy to config/secrets.env and fill in real values.
# NEVER commit config/secrets.env to git.

MT5_LOGIN=12345678
MT5_PASSWORD=your_password_here
MT5_SERVER=YourBroker-Demo

# Optional: Telegram (used in Phase 7)
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
```

- [ ] **Step 5: Create `README.md`**

```markdown
# Trend Following Bot

AI-driven trend-following trading bot for XAU/USD (Gold) on MetaTrader 5.

## Phase 1 — Project Skeleton + MT5 Data Collector

This phase delivers:
- Project scaffolding (config, logging, DB schema)
- MT5 connection wrapper
- Historical OHLCV data collector → Parquet

## Setup

```bash
# Create venv
python -m venv .venv
.venv\Scripts\activate     # PowerShell
pip install -e ".[dev]"

# Copy secrets
copy config\secrets.env.example config\secrets.env
# Edit secrets.env with your MT5 credentials
```

## Usage

```bash
# Download historical OHLCV
python scripts/download_history.py --symbol XAUUSD --years 5

# Run tests
pytest
```

## Project Layout

See [docs/superpowers/specs/](docs/superpowers/specs/) for design.
See [docs/superpowers/plans/](docs/superpowers/plans/) for implementation plans.
```

- [ ] **Step 6: Create empty package files**

Create these files with content `""` (empty):
- `src/__init__.py`
- `src/data/__init__.py`
- `src/utils/__init__.py`
- `tests/__init__.py`
- `data/.gitkeep`
- `data/raw/.gitkeep`

- [ ] **Step 7: Create `tests/conftest.py`**

```python
"""Pytest fixtures shared across all tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Ensure src is importable
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """Temporary data directory with raw/processed subdirs."""
    (tmp_path / "raw").mkdir()
    (tmp_path / "processed").mkdir()
    return tmp_path


@pytest.fixture
def mock_mt5_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set fake MT5 credentials in env."""
    monkeypatch.setenv("MT5_LOGIN", "99999999")
    monkeypatch.setenv("MT5_PASSWORD", "fake_password")
    monkeypatch.setenv("MT5_SERVER", "Fake-Demo")
```

- [ ] **Step 8: Install package + dev deps**

Run in PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Expected: All deps install without error. Verify `pytest --version` works.

- [ ] **Step 9: Run pytest baseline**

```powershell
pytest
```

Expected: `no tests ran` (or "collected 0 items") — confirms pytest configured correctly.

- [ ] **Step 10: Commit**

```powershell
git add pyproject.toml .gitignore README.md config/ src/ tests/ data/
git commit -m "feat(phase1): project skeleton with config, packaging, test harness"
```

---

## Task 2: Config loader (pydantic-settings)

**Files:**
- Create: `src/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_config.py`:
```python
"""Tests for src/config.py — Pydantic settings loader."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Settings, load_settings


def test_load_settings_from_yaml(tmp_path: Path, mock_mt5_env: None) -> None:
    yaml_content = """
project:
  name: test-bot
  version: 0.0.1
paths:
  data_raw: data/raw
  data_processed: data/processed
  models: data/models
  logs: logs
trading:
  primary_symbol: XAUUSD
  symbols: [XAUUSD]
  timeframes: [M15, H1, H4]
mt5:
  connection_timeout_ms: 60000
  retry_attempts: 3
  retry_delay_sec: 2
data_collection:
  history_years: 5
  batch_size: 100000
  default_start_year: 2021
database:
  url: sqlite:///test.db
  echo: false
logging:
  level: INFO
  rotation: 10 MB
  retention: 30 days
"""
    yaml_path = tmp_path / "settings.yaml"
    yaml_path.write_text(yaml_content)

    settings = load_settings(yaml_path=yaml_path)

    assert settings.project.name == "test-bot"
    assert settings.trading.primary_symbol == "XAUUSD"
    assert settings.trading.timeframes == ["M15", "H1", "H4"]
    assert settings.mt5.login == 99999999  # from env
    assert settings.mt5.password == "fake_password"


def test_settings_missing_mt5_credentials_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MT5_LOGIN", raising=False)
    monkeypatch.delenv("MT5_PASSWORD", raising=False)
    monkeypatch.delenv("MT5_SERVER", raising=False)

    yaml_path = tmp_path / "settings.yaml"
    yaml_path.write_text("project:\n  name: x\n  version: 0\n")

    with pytest.raises(Exception):  # ValidationError or similar
        load_settings(yaml_path=yaml_path)
```

- [ ] **Step 2: Run test to verify it fails**

```powershell
pytest tests/test_config.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'src.config'`

- [ ] **Step 3: Implement `src/config.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

```powershell
pytest tests/test_config.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/config.py tests/test_config.py
git commit -m "feat(config): pydantic-settings loader for YAML + env"
```

---

## Task 3: Logging setup (loguru)

**Files:**
- Create: `src/utils/logging.py`
- Create: `tests/test_logging.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_logging.py`:
```python
"""Tests for src/utils/logging.py."""
from __future__ import annotations

from pathlib import Path

from src.utils.logging import setup_logging, get_logger


def test_setup_logging_creates_log_file(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    setup_logging(log_dir=log_dir, level="INFO")
    logger = get_logger("test")
    logger.info("hello world")

    log_files = list(log_dir.glob("*.log"))
    assert len(log_files) >= 1
    content = log_files[0].read_text(encoding="utf-8")
    assert "hello world" in content


def test_get_logger_returns_named_logger() -> None:
    logger = get_logger("my_module")
    # Loguru returns same singleton, but bound with extra context
    assert logger is not None
```

- [ ] **Step 2: Run test to verify it fails**

```powershell
pytest tests/test_logging.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'src.utils.logging'`

- [ ] **Step 3: Implement `src/utils/logging.py`**

```python
"""Centralized loguru setup. Use get_logger(name) everywhere."""
from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def setup_logging(
    log_dir: Path | str = "logs",
    level: str = "INFO",
    rotation: str = "10 MB",
    retention: str = "30 days",
) -> None:
    """Configure loguru sinks: stderr + rotating file."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()  # drop default stderr handler

    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
               "<level>{message}</level>",
    )

    logger.add(
        log_dir / "bot_{time:YYYY-MM-DD}.log",
        level=level,
        rotation=rotation,
        retention=retention,
        encoding="utf-8",
        enqueue=True,
    )


def get_logger(name: str):
    """Return a logger bound with module name."""
    return logger.bind(name=name)
```

- [ ] **Step 4: Run test to verify it passes**

```powershell
pytest tests/test_logging.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/utils/logging.py tests/test_logging.py
git commit -m "feat(logging): loguru setup with rotating file + stderr sinks"
```

---

## Task 4: SQLite schema (SQLAlchemy)

**Files:**
- Create: `src/utils/db.py`
- Create: `tests/test_db.py`

State DB stores live state in later phases. For Phase 1 we set up the schema and verify table creation. Only `bars` table is populated by Phase 1 (and only optionally — Parquet is primary storage for historical OHLCV).

- [ ] **Step 1: Write the failing test**

Create `tests/test_db.py`:
```python
"""Tests for src/utils/db.py — SQLAlchemy schema."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.utils.db import Bar, create_engine_and_schema, session_scope


def test_create_engine_creates_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    engine = create_engine_and_schema(f"sqlite:///{db_path}")

    assert db_path.exists()

    from sqlalchemy import inspect
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())

    assert "bars" in tables


def test_insert_and_query_bar(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    engine = create_engine_and_schema(f"sqlite:///{db_path}")

    with session_scope(engine) as session:
        bar = Bar(
            symbol="XAUUSD",
            timeframe="M15",
            timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
            open=2000.0, high=2010.0, low=1995.0, close=2005.0,
            volume=1234, spread=20,
        )
        session.add(bar)

    with session_scope(engine) as session:
        rows = session.query(Bar).all()
        assert len(rows) == 1
        assert rows[0].symbol == "XAUUSD"
        assert rows[0].close == 2005.0


def test_duplicate_bar_raises(tmp_path: Path) -> None:
    """Composite unique constraint on (symbol, timeframe, timestamp)."""
    db_path = tmp_path / "test.db"
    engine = create_engine_and_schema(f"sqlite:///{db_path}")

    ts = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    with session_scope(engine) as session:
        session.add(Bar(symbol="XAUUSD", timeframe="M15", timestamp=ts,
                        open=1, high=1, low=1, close=1, volume=1, spread=1))

    with pytest.raises(Exception):  # IntegrityError
        with session_scope(engine) as session:
            session.add(Bar(symbol="XAUUSD", timeframe="M15", timestamp=ts,
                            open=2, high=2, low=2, close=2, volume=2, spread=2))
```

- [ ] **Step 2: Run test to verify it fails**

```powershell
pytest tests/test_db.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'src.utils.db'`

- [ ] **Step 3: Implement `src/utils/db.py`**

```python
"""SQLAlchemy schema + session management for state DB."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from sqlalchemy import (
    DateTime,
    Engine,
    Float,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Bar(Base):
    """Single OHLCV bar. Composite unique on (symbol, timeframe, timestamp)."""
    __tablename__ = "bars"
    __table_args__ = (
        UniqueConstraint("symbol", "timeframe", "timestamp", name="uq_bars_sym_tf_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(16), index=True)
    timeframe: Mapped[str] = mapped_column(String(8), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    open: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)
    volume: Mapped[int] = mapped_column(Integer)
    spread: Mapped[int] = mapped_column(Integer, default=0)


def create_engine_and_schema(url: str, echo: bool = False) -> Engine:
    """Create engine, ensure parent dir exists, create all tables."""
    if url.startswith("sqlite:///"):
        db_path = Path(url.replace("sqlite:///", ""))
        db_path.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(url, echo=echo, future=True)
    Base.metadata.create_all(engine)
    return engine


@contextmanager
def session_scope(engine: Engine) -> Iterator[Session]:
    """Transactional session context. Commits on success, rolls back on error."""
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
```

- [ ] **Step 4: Run test to verify it passes**

```powershell
pytest tests/test_db.py -v
```

Expected: 3 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/utils/db.py tests/test_db.py
git commit -m "feat(db): SQLAlchemy schema with Bar table + session scope"
```

---

## Task 5: MT5 Connector (mockable)

**Files:**
- Create: `src/data/mt5_connector.py`
- Create: `tests/test_mt5_connector.py`

The MT5 official Python package only works on Windows with MT5 terminal installed. We design the connector so tests can mock it.

- [ ] **Step 1: Write the failing test**

Create `tests/test_mt5_connector.py`:
```python
"""Tests for src/data/mt5_connector.py with mocked MT5 module."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.data.mt5_connector import MT5Connector, MT5ConnectionError


@pytest.fixture
def fake_mt5() -> MagicMock:
    m = MagicMock()
    m.initialize.return_value = True
    m.login.return_value = True
    m.shutdown.return_value = None
    m.last_error.return_value = (0, "ok")
    m.terminal_info.return_value = MagicMock(connected=True)
    m.account_info.return_value = MagicMock(login=99999999, server="Fake-Demo", balance=10000.0)
    return m


def test_connect_success(fake_mt5: MagicMock) -> None:
    conn = MT5Connector(
        login=99999999, password="x", server="Fake-Demo",
        mt5_module=fake_mt5,
    )
    conn.connect()

    fake_mt5.initialize.assert_called_once()
    fake_mt5.login.assert_called_once_with(99999999, password="x", server="Fake-Demo")
    assert conn.is_connected()


def test_connect_initialize_failure_raises(fake_mt5: MagicMock) -> None:
    fake_mt5.initialize.return_value = False
    fake_mt5.last_error.return_value = (-1, "init failed")

    conn = MT5Connector(login=1, password="x", server="s", mt5_module=fake_mt5)
    with pytest.raises(MT5ConnectionError, match="init failed"):
        conn.connect()


def test_connect_login_failure_raises(fake_mt5: MagicMock) -> None:
    fake_mt5.initialize.return_value = True
    fake_mt5.login.return_value = False
    fake_mt5.last_error.return_value = (-2, "login failed")

    conn = MT5Connector(login=1, password="x", server="s", mt5_module=fake_mt5)
    with pytest.raises(MT5ConnectionError, match="login failed"):
        conn.connect()


def test_disconnect_calls_shutdown(fake_mt5: MagicMock) -> None:
    conn = MT5Connector(login=1, password="x", server="s", mt5_module=fake_mt5)
    conn.connect()
    conn.disconnect()
    fake_mt5.shutdown.assert_called_once()
    assert not conn.is_connected()


def test_context_manager_disconnects_on_exit(fake_mt5: MagicMock) -> None:
    with MT5Connector(login=1, password="x", server="s", mt5_module=fake_mt5) as conn:
        assert conn.is_connected()
    fake_mt5.shutdown.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

```powershell
pytest tests/test_mt5_connector.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'src.data.mt5_connector'`

- [ ] **Step 3: Implement `src/data/mt5_connector.py`**

```python
"""MT5 connection wrapper. Owns init/login/shutdown lifecycle only."""
from __future__ import annotations

from types import ModuleType
from typing import Any

from src.utils.logging import get_logger

log = get_logger(__name__)


class MT5ConnectionError(Exception):
    """Raised when MT5 init or login fails."""


class MT5Connector:
    """Thin lifecycle wrapper around the MetaTrader5 module.

    Usage:
        with MT5Connector(login=..., password=..., server=...) as conn:
            # MT5 is initialized & logged in
            ...
        # auto disconnected on exit
    """

    def __init__(
        self,
        login: int,
        password: str,
        server: str,
        timeout_ms: int = 60000,
        mt5_module: ModuleType | Any | None = None,
    ) -> None:
        self._login = login
        self._password = password
        self._server = server
        self._timeout_ms = timeout_ms
        self._connected = False
        if mt5_module is None:
            import MetaTrader5 as _mt5  # imported lazily for testability
            self._mt5 = _mt5
        else:
            self._mt5 = mt5_module

    def connect(self) -> None:
        log.info(f"MT5 initialize (server={self._server}, login={self._login})")
        if not self._mt5.initialize(timeout=self._timeout_ms):
            code, msg = self._mt5.last_error()
            raise MT5ConnectionError(f"initialize failed ({code}): {msg}")

        if not self._mt5.login(self._login, password=self._password, server=self._server):
            code, msg = self._mt5.last_error()
            self._mt5.shutdown()
            raise MT5ConnectionError(f"login failed ({code}): {msg}")

        self._connected = True
        try:
            info = self._mt5.account_info()
            log.info(f"MT5 connected: account={info.login} server={info.server} balance={info.balance}")
        except Exception:
            log.warning("connected but account_info unavailable")

    def disconnect(self) -> None:
        if self._connected:
            self._mt5.shutdown()
            self._connected = False
            log.info("MT5 shutdown")

    def is_connected(self) -> bool:
        return self._connected

    @property
    def mt5(self) -> Any:
        """Underlying module for callers that need raw API."""
        return self._mt5

    def __enter__(self) -> MT5Connector:
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.disconnect()
```

- [ ] **Step 4: Run test to verify it passes**

```powershell
pytest tests/test_mt5_connector.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/data/mt5_connector.py tests/test_mt5_connector.py
git commit -m "feat(mt5): connection wrapper with mockable module injection"
```

---

## Task 6: Historical OHLCV Collector

**Files:**
- Create: `src/data/mt5_collector.py`
- Create: `tests/test_mt5_collector.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_mt5_collector.py`:
```python
"""Tests for src/data/mt5_collector.py with mocked MT5 module."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.data.mt5_collector import MT5Collector, Timeframe


@pytest.fixture
def fake_rates() -> np.ndarray:
    """Synthetic MT5 rates array: 5 M15 bars."""
    dtype = [
        ("time", "i8"),
        ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"),
        ("tick_volume", "i8"), ("spread", "i4"), ("real_volume", "i8"),
    ]
    base = int(datetime(2026, 1, 1, 0, 0, tzinfo=UTC).timestamp())
    rows = []
    for i in range(5):
        rows.append((
            base + i * 900,  # 15-min increments
            2000.0 + i, 2010.0 + i, 1995.0 + i, 2005.0 + i,
            1000 + i * 10, 20, 0,
        ))
    return np.array(rows, dtype=dtype)


@pytest.fixture
def fake_mt5(fake_rates: np.ndarray) -> MagicMock:
    m = MagicMock()
    m.TIMEFRAME_M15 = 15
    m.TIMEFRAME_H1 = 60
    m.TIMEFRAME_H4 = 240
    m.copy_rates_range.return_value = fake_rates
    m.last_error.return_value = (0, "ok")
    return m


def test_fetch_bars_returns_dataframe(fake_mt5: MagicMock) -> None:
    collector = MT5Collector(mt5_module=fake_mt5)
    df = collector.fetch_bars(
        symbol="XAUUSD",
        timeframe=Timeframe.M15,
        date_from=datetime(2026, 1, 1, tzinfo=UTC),
        date_to=datetime(2026, 1, 2, tzinfo=UTC),
    )

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 5
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume", "spread"]
    assert df["timestamp"].dt.tz is not None  # tz-aware
    assert df["close"].iloc[0] == 2005.0


def test_fetch_bars_empty_returns_empty_dataframe(fake_mt5: MagicMock) -> None:
    fake_mt5.copy_rates_range.return_value = np.array([], dtype=[("time", "i8")])
    collector = MT5Collector(mt5_module=fake_mt5)
    df = collector.fetch_bars(
        symbol="XAUUSD",
        timeframe=Timeframe.M15,
        date_from=datetime(2026, 1, 1, tzinfo=UTC),
        date_to=datetime(2026, 1, 2, tzinfo=UTC),
    )
    assert df.empty
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume", "spread"]


def test_fetch_bars_none_response_raises(fake_mt5: MagicMock) -> None:
    fake_mt5.copy_rates_range.return_value = None
    fake_mt5.last_error.return_value = (-3, "no data")
    collector = MT5Collector(mt5_module=fake_mt5)

    with pytest.raises(RuntimeError, match="no data"):
        collector.fetch_bars(
            symbol="XAUUSD",
            timeframe=Timeframe.M15,
            date_from=datetime(2026, 1, 1, tzinfo=UTC),
            date_to=datetime(2026, 1, 2, tzinfo=UTC),
        )


def test_save_to_parquet(tmp_path: Path, fake_mt5: MagicMock) -> None:
    collector = MT5Collector(mt5_module=fake_mt5)
    df = collector.fetch_bars(
        symbol="XAUUSD",
        timeframe=Timeframe.M15,
        date_from=datetime(2026, 1, 1, tzinfo=UTC),
        date_to=datetime(2026, 1, 2, tzinfo=UTC),
    )
    out = collector.save_to_parquet(df, tmp_path, symbol="XAUUSD", timeframe=Timeframe.M15)

    assert out.exists()
    assert out.suffix == ".parquet"
    reloaded = pd.read_parquet(out)
    assert len(reloaded) == 5
    assert reloaded["close"].iloc[0] == 2005.0


def test_timeframe_to_mt5_constant(fake_mt5: MagicMock) -> None:
    collector = MT5Collector(mt5_module=fake_mt5)
    assert collector._timeframe_const(Timeframe.M15) == 15
    assert collector._timeframe_const(Timeframe.H1) == 60
    assert collector._timeframe_const(Timeframe.H4) == 240
```

- [ ] **Step 2: Run test to verify it fails**

```powershell
pytest tests/test_mt5_collector.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'src.data.mt5_collector'`

- [ ] **Step 3: Implement `src/data/mt5_collector.py`**

```python
"""Historical OHLCV collector. Pulls bars from MT5, returns tidy DataFrame, saves Parquet."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

log = get_logger(__name__)


class Timeframe(str, Enum):
    M5 = "M5"
    M15 = "M15"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"


_OUTPUT_COLUMNS: list[str] = [
    "timestamp", "open", "high", "low", "close", "volume", "spread",
]


class MT5Collector:
    """Fetch historical OHLCV bars from MT5 and persist to Parquet.

    Caller is responsible for connecting MT5 first (via MT5Connector).
    """

    def __init__(self, mt5_module: ModuleType | Any | None = None) -> None:
        if mt5_module is None:
            import MetaTrader5 as _mt5
            self._mt5 = _mt5
        else:
            self._mt5 = mt5_module

    def _timeframe_const(self, tf: Timeframe) -> int:
        mapping = {
            Timeframe.M5: self._mt5.TIMEFRAME_M5 if hasattr(self._mt5, "TIMEFRAME_M5") else 5,
            Timeframe.M15: self._mt5.TIMEFRAME_M15,
            Timeframe.H1: self._mt5.TIMEFRAME_H1,
            Timeframe.H4: self._mt5.TIMEFRAME_H4,
            Timeframe.D1: self._mt5.TIMEFRAME_D1 if hasattr(self._mt5, "TIMEFRAME_D1") else 1440,
        }
        return mapping[tf]

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        date_from: datetime,
        date_to: datetime,
    ) -> pd.DataFrame:
        """Fetch bars in [date_from, date_to). Returns DataFrame with columns _OUTPUT_COLUMNS."""
        tf_const = self._timeframe_const(timeframe)
        log.info(f"fetch_bars symbol={symbol} tf={timeframe} from={date_from} to={date_to}")

        rates = self._mt5.copy_rates_range(symbol, tf_const, date_from, date_to)
        if rates is None:
            code, msg = self._mt5.last_error()
            raise RuntimeError(f"copy_rates_range failed ({code}): {msg}")

        if len(rates) == 0:
            log.warning(f"no bars returned for {symbol} {timeframe} {date_from}..{date_to}")
            return pd.DataFrame(columns=_OUTPUT_COLUMNS)

        df = pd.DataFrame(rates)
        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.rename(columns={"tick_volume": "volume"})
        df = df[["timestamp", "open", "high", "low", "close", "volume", "spread"]]
        log.info(f"fetched {len(df)} bars")
        return df

    def save_to_parquet(
        self,
        df: pd.DataFrame,
        out_dir: Path | str,
        symbol: str,
        timeframe: Timeframe,
    ) -> Path:
        """Save DataFrame to `<out_dir>/<symbol>_<timeframe>.parquet`."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{symbol}_{timeframe.value}.parquet"
        df.to_parquet(out_path, engine="pyarrow", index=False)
        log.info(f"saved {len(df)} rows to {out_path}")
        return out_path
```

- [ ] **Step 4: Run test to verify it passes**

```powershell
pytest tests/test_mt5_collector.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/data/mt5_collector.py tests/test_mt5_collector.py
git commit -m "feat(collector): MT5 historical OHLCV fetcher with Parquet save"
```

---

## Task 7: CLI script — `scripts/download_history.py`

**Files:**
- Create: `scripts/download_history.py`
- Create: `tests/test_download_history.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_download_history.py`:
```python
"""Integration-style test for the CLI orchestration. Uses CliRunner + mocked MT5."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from scripts.download_history import cli


def test_cli_downloads_all_timeframes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MT5_LOGIN", "99999999")
    monkeypatch.setenv("MT5_PASSWORD", "x")
    monkeypatch.setenv("MT5_SERVER", "Fake-Demo")

    # Create minimal settings.yaml in tmp_path
    settings_yaml = tmp_path / "settings.yaml"
    settings_yaml.write_text("""
project: {name: test, version: '0.1'}
paths: {data_raw: data/raw, data_processed: data/processed, models: data/models, logs: logs}
trading: {primary_symbol: XAUUSD, symbols: [XAUUSD], timeframes: [M15, H1, H4]}
mt5: {connection_timeout_ms: 60000, retry_attempts: 3, retry_delay_sec: 2}
data_collection: {history_years: 1, batch_size: 100000, default_start_year: 2025}
database: {url: 'sqlite:///test.db', echo: false}
logging: {level: INFO, rotation: 10 MB, retention: 30 days}
""")

    fake_mt5 = MagicMock()
    fake_mt5.initialize.return_value = True
    fake_mt5.login.return_value = True
    fake_mt5.last_error.return_value = (0, "ok")
    fake_mt5.account_info.return_value = MagicMock(login=99999999, server="Fake", balance=10000)
    fake_mt5.TIMEFRAME_M15 = 15
    fake_mt5.TIMEFRAME_H1 = 60
    fake_mt5.TIMEFRAME_H4 = 240

    import numpy as np
    dtype = [("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
             ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"), ("real_volume", "i8")]
    fake_mt5.copy_rates_range.return_value = np.array(
        [(1735689600, 2000, 2010, 1995, 2005, 1000, 20, 0)], dtype=dtype
    )

    out_dir = tmp_path / "out"
    runner = CliRunner()

    with patch("scripts.download_history._import_mt5", return_value=fake_mt5):
        result = runner.invoke(cli, [
            "--symbol", "XAUUSD",
            "--years", "1",
            "--settings", str(settings_yaml),
            "--output", str(out_dir),
        ])

    assert result.exit_code == 0, result.output
    assert (out_dir / "XAUUSD_M15.parquet").exists()
    assert (out_dir / "XAUUSD_H1.parquet").exists()
    assert (out_dir / "XAUUSD_H4.parquet").exists()
```

- [ ] **Step 2: Run test to verify it fails**

```powershell
pytest tests/test_download_history.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.download_history'`

- [ ] **Step 3: Create `scripts/__init__.py`**

Empty file: `scripts/__init__.py` (content: `""`).

- [ ] **Step 4: Implement `scripts/download_history.py`**

```python
"""CLI: download N years of historical OHLCV for a symbol across all timeframes.

Usage:
    python scripts/download_history.py --symbol XAUUSD --years 5
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import click

from src.config import load_settings
from src.data.mt5_collector import MT5Collector, Timeframe
from src.data.mt5_connector import MT5Connector
from src.utils.logging import get_logger, setup_logging

log = get_logger(__name__)


def _import_mt5() -> ModuleType | Any:
    """Lazy MT5 import; patched in tests."""
    import MetaTrader5 as mt5
    return mt5


@click.command()
@click.option("--symbol", required=True, help="Trading symbol, e.g. XAUUSD")
@click.option("--years", default=5, type=int, help="Years of history to fetch")
@click.option("--settings", default="config/settings.yaml", type=click.Path(exists=True))
@click.option("--output", default=None, type=click.Path(), help="Override output dir")
def cli(symbol: str, years: int, settings: str, output: str | None) -> None:
    """Download historical bars and save Parquet for M15/H1/H4."""
    cfg = load_settings(yaml_path=Path(settings))
    setup_logging(log_dir=cfg.paths.logs, level=cfg.logging.level)

    out_dir = Path(output) if output else Path(cfg.paths.data_raw)
    out_dir.mkdir(parents=True, exist_ok=True)

    date_to = datetime.now(tz=UTC)
    date_from = date_to - timedelta(days=365 * years)
    log.info(f"download window: {date_from.isoformat()} → {date_to.isoformat()}")

    mt5_module = _import_mt5()

    connector = MT5Connector(
        login=cfg.mt5.login,
        password=cfg.mt5.password,
        server=cfg.mt5.server,
        timeout_ms=cfg.mt5.connection_timeout_ms,
        mt5_module=mt5_module,
    )

    with connector:
        collector = MT5Collector(mt5_module=mt5_module)
        for tf_str in cfg.trading.timeframes:
            tf = Timeframe(tf_str)
            df = collector.fetch_bars(symbol, tf, date_from, date_to)
            if df.empty:
                log.warning(f"no data for {symbol} {tf}")
                continue
            collector.save_to_parquet(df, out_dir, symbol, tf)

    log.info("download complete")


if __name__ == "__main__":
    cli()
```

- [ ] **Step 5: Run test to verify it passes**

```powershell
pytest tests/test_download_history.py -v
```

Expected: 1 passed.

- [ ] **Step 6: Run full test suite**

```powershell
pytest
```

Expected: All tests pass (config 2 + logging 2 + db 3 + connector 5 + collector 5 + cli 1 = 18 tests).

- [ ] **Step 7: Commit**

```powershell
git add scripts/ tests/test_download_history.py
git commit -m "feat(cli): download_history.py orchestrates connector + collector"
```

---

## Task 8: Manual integration smoke test (real MT5)

**Files:**
- Create: `docs/RUNBOOK_phase1.md`

This task is manual — verify the system works against a real MT5 install on the user's VPS. Document the exact steps so they're repeatable.

- [ ] **Step 1: Create `docs/RUNBOOK_phase1.md`**

```markdown
# Phase 1 Runbook — Manual Smoke Test

## Prerequisites
- Windows machine with MetaTrader 5 terminal installed
- MT5 demo account (FTMO, Exness, IC Markets, or similar — needs M15/H1/H4 history for XAUUSD)
- Python 3.11 venv set up (see README)

## Steps

### 1. Configure credentials

```powershell
cd "C:\Trend following"
copy config\secrets.env.example config\secrets.env
notepad config\secrets.env
```

Fill in real `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`. Save and close.

### 2. Set environment variables (PowerShell session)

```powershell
$env:MT5_LOGIN = "your_login"
$env:MT5_PASSWORD = "your_password"
$env:MT5_SERVER = "your_server"
```

(Or load via dotenv — out of Phase 1 scope.)

### 3. Open MT5 terminal manually

Launch MT5, log in to the demo account, leave it running. The Python `MetaTrader5` library connects to a running terminal.

### 4. Run the downloader (small slice first)

```powershell
.venv\Scripts\Activate.ps1
python scripts/download_history.py --symbol XAUUSD --years 1
```

Expected output (loguru, colored):
```
... INFO ... MT5 initialize (server=..., login=...)
... INFO ... MT5 connected: account=... server=... balance=...
... INFO ... fetch_bars symbol=XAUUSD tf=Timeframe.M15 from=... to=...
... INFO ... fetched ~35040 bars
... INFO ... saved ... to data/raw/XAUUSD_M15.parquet
... (repeat for H1, H4)
... INFO ... download complete
```

### 5. Verify outputs

```powershell
dir data\raw
```

Expected files:
- `XAUUSD_M15.parquet` (~1-3 MB for 1 year)
- `XAUUSD_H1.parquet` (~200-500 KB)
- `XAUUSD_H4.parquet` (~50-150 KB)

### 6. Sanity-check the data in Python

```powershell
python -c "import pandas as pd; df = pd.read_parquet('data/raw/XAUUSD_M15.parquet'); print(df.head()); print(df.tail()); print('rows:', len(df)); print('range:', df['timestamp'].min(), '→', df['timestamp'].max())"
```

Verify:
- Timestamps are timezone-aware UTC
- Prices look reasonable (XAU ~$1800-2500 range over recent years)
- No huge gaps (weekends OK)
- Volume is positive integers

### 7. Scale up to 5 years (production data)

Once 1-year works, run the full pull:

```powershell
python scripts/download_history.py --symbol XAUUSD --years 5
```

Expected: ~5-10 minutes runtime, parquet files 5-10× larger.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `initialize failed (-10005)` | MT5 terminal not running | Open MT5 first |
| `login failed (-6)` | Bad credentials | Re-check secrets.env |
| `no bars returned` | Symbol not in Market Watch | Right-click symbols → Show All in MT5 |
| Empty parquet | Date range before broker history | Reduce `--years` |
| `ModuleNotFoundError: MetaTrader5` | Not pip-installed | `pip install MetaTrader5` |
```

- [ ] **Step 2: Commit**

```powershell
git add docs/RUNBOOK_phase1.md
git commit -m "docs(phase1): runbook for manual smoke test against real MT5"
```

- [ ] **Step 3: Manual execution by user**

User performs steps 1-7 of the runbook on the actual VPS. Reports back:
- Did download complete?
- File sizes match expectations?
- Sanity check data looks valid?

If anything fails, debug and patch before moving to Phase 2.

---

## Task 9: Final phase verification

- [ ] **Step 1: Run full test suite with coverage**

```powershell
pytest --cov=src --cov=scripts --cov-report=term-missing
```

Expected: All 18 tests pass. Coverage > 80% on src/ and scripts/.

- [ ] **Step 2: Run ruff lint check**

```powershell
ruff check src/ tests/ scripts/
```

Expected: No errors (warnings OK to fix).

- [ ] **Step 3: Verify Parquet files exist (from runbook)**

```powershell
dir data\raw
```

Expected: 3 parquet files for XAUUSD (M15, H1, H4) with realistic sizes.

- [ ] **Step 4: Tag Phase 1 complete**

```powershell
git tag -a phase1-complete -m "Phase 1 complete: skeleton + MT5 collector + Parquet output"
```

- [ ] **Step 5: Update README**

Add a "Phase Status" section showing Phase 1 ✓ and Phase 2 in planning.

```powershell
# Edit README.md to append:
# ## Phase Status
# - ✅ Phase 1: Skeleton + MT5 collector (tagged: phase1-complete)
# - 🚧 Phase 2: Feature engineering + HMM regime (next)
git add README.md
git commit -m "docs: mark phase 1 complete"
```

---

## Phase 1 Deliverables Checklist

After all tasks completed, the following must exist and work:

- [ ] `pytest` runs green (18+ tests)
- [ ] `python scripts/download_history.py --symbol XAUUSD --years 5` produces 3 Parquet files
- [ ] `data/raw/XAUUSD_M15.parquet` loadable by pandas, ~5 years of bars
- [ ] `data/raw/XAUUSD_H1.parquet` loadable
- [ ] `data/raw/XAUUSD_H4.parquet` loadable
- [ ] `config/settings.yaml` + `config/secrets.env.example` documented
- [ ] `docs/RUNBOOK_phase1.md` followable end-to-end
- [ ] Git tag `phase1-complete`

**Inputs to Phase 2:**
- `data/raw/XAUUSD_{M15,H1,H4}.parquet` — tidy OHLCV bars
- `src/utils/db.py` — schema ready for HMM regime states (added Phase 2)
- `src/utils/logging.py` — loguru ready

**Estimated execution time:** 1 working week (tasks 1-9), assuming engineer can run tests interactively.
