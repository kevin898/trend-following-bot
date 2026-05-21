"""Tests for src/data/mt5_connector.py with mocked MT5 module."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.data.mt5_connector import MT5ConnectionError, MT5Connector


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
