# src/server/zmq_server.py
"""ZeroMQ REP server: receives M15 bar data from MT5 EA and returns trade commands.

Protocol (JSON over ZMQ REQ/REP):
  Request:  bar_data dict (see Orchestrator.process_bar docstring)
  Reply:    command dict {"action": str, "lots": float, "sl_pts": float,
                          "mode": str, "reason": str}

Listens on tcp://*:5555 by default (same host as MT5 on Windows VPS).
Never crashes on malformed requests -- returns HOLD with error reason.
ASCII-only strings (Windows UnicodeEncodeError prevention).
"""
from __future__ import annotations

import json
import threading
from typing import Callable

import zmq

from src.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_PORT: int = 5555
DEFAULT_ADDR: str = f"tcp://*:{DEFAULT_PORT}"

_ERR_CMD = {"action": "HOLD", "lots": 0.0, "sl_pts": 0.0, "mode": "LIVE", "reason": ""}


class ZmqServer:
    """ZeroMQ REP socket server that calls orchestrator_fn on each received bar.

    Args:
        orchestrator_fn: callable(bar_data: dict) -> command_dict
        bind_addr:       ZMQ bind address (default "tcp://*:5555")
    """

    def __init__(
        self,
        orchestrator_fn: Callable[[dict], dict],
        bind_addr: str = DEFAULT_ADDR,
    ) -> None:
        self._fn = orchestrator_fn
        self._bind_addr = bind_addr
        self._running = False
        self._ctx: zmq.Context | None = None
        self._socket: zmq.Socket | None = None
        self._thread: threading.Thread | None = None

    def start(self, *, block: bool = True) -> None:
        """Start the server loop.

        Args:
            block: if True, runs in caller thread (blocking).
                   if False, runs in background daemon thread.
        """
        if self._running:
            raise RuntimeError("ZmqServer is already running")
        if block:
            self._serve()
        else:
            self._thread = threading.Thread(
                target=self._serve, daemon=True, name="ZmqServerThread"
            )
            self._thread.start()

    def stop(self) -> None:
        """Signal the server loop to exit on the next receive timeout."""
        self._running = False

    def join(self, timeout: float = 5.0) -> None:
        """Wait for the background thread to finish after stop()."""
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _serve(self) -> None:
        """Main REP loop. Blocks until stop() is called."""
        self._ctx = zmq.Context()
        self._socket = self._ctx.socket(zmq.REP)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVTIMEO, 1000)  # 1s timeout enables graceful stop
        self._socket.bind(self._bind_addr)
        self._running = True
        log.info(f"ZMQ server listening on {self._bind_addr}")

        try:
            while self._running:
                try:
                    raw = self._socket.recv_string()
                except zmq.Again:
                    continue  # receive timeout: re-check _running
                except zmq.ZMQError:
                    break  # socket closed by stop()

                reply = self._handle(raw)
                try:
                    self._socket.send_string(reply)
                except zmq.ZMQError:
                    break
        finally:
            self._running = False
            if self._socket is not None and not self._socket.closed:
                self._socket.close(linger=0)
            if self._ctx is not None:
                self._ctx.term()
            log.info("ZMQ server stopped")

    def _handle(self, raw: str) -> str:
        """Process one message. Returns JSON reply string. Never raises."""
        try:
            bar_data = json.loads(raw)
        except Exception as exc:
            log.warning(f"JSON decode error: {exc!r}")
            return json.dumps({**_ERR_CMD, "reason": "json_error"})

        try:
            cmd = self._fn(bar_data)
            return json.dumps(cmd)
        except Exception as exc:  # noqa: BLE001
            log.warning(f"Orchestrator error: {exc!r}")
            return json.dumps({**_ERR_CMD, "reason": "orchestrator_error"})
