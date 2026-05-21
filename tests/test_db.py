"""Tests for src/utils/db.py — SQLAlchemy schema."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError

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

    with pytest.raises(IntegrityError), session_scope(engine) as session:
        session.add(Bar(symbol="XAUUSD", timeframe="M15", timestamp=ts,
                        open=2, high=2, low=2, close=2, volume=2, spread=2))
