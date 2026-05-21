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
            log.info(
                f"MT5 connected: account={info.login} server={info.server} "
                f"balance={info.balance}"
            )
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
