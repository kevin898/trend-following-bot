# tests/test_zmq_server.py
"""Tests for ZmqServer: unit tests for _handle and integration round-trip.

All ASCII strings.
"""
from __future__ import annotations

import json
import time

import pytest
import zmq

from src.server.zmq_server import ZmqServer


def _mock_fn(bar_data: dict) -> dict:
    """Returns BUY command for any input."""
    return {"action": "BUY", "lots": 0.03, "sl_pts": 22.5, "mode": "LIVE", "reason": ""}


def test_handle_valid_request():
    """_handle returns valid JSON for well-formed input."""
    server = ZmqServer(orchestrator_fn=_mock_fn)
    reply = server._handle('{"close": 2000.0, "spread_pts": 20.0}')
    cmd = json.loads(reply)
    assert cmd["action"] == "BUY"
    assert cmd["lots"] == pytest.approx(0.03)


def test_handle_malformed_json():
    """_handle returns HOLD with json_error reason for malformed JSON."""
    server = ZmqServer(orchestrator_fn=_mock_fn)
    reply = server._handle("not valid json {{{")
    cmd = json.loads(reply)
    assert cmd["action"] == "HOLD"
    assert "json_error" in cmd["reason"]


def test_handle_orchestrator_exception():
    """_handle catches exceptions from orchestrator_fn and returns HOLD."""
    def bad_fn(bar_data: dict) -> dict:
        raise RuntimeError("orchestrator blew up")

    server = ZmqServer(orchestrator_fn=bad_fn)
    reply = server._handle('{"close": 2000.0}')
    cmd = json.loads(reply)
    assert cmd["action"] == "HOLD"
    assert "orchestrator_error" in cmd["reason"]


def test_round_trip_background_thread():
    """Server running in background thread responds correctly to ZMQ client."""
    port = 5599  # use non-default port to avoid conflicts

    server = ZmqServer(
        orchestrator_fn=_mock_fn,
        bind_addr=f"tcp://*:{port}",
    )
    server.start(block=False)
    time.sleep(0.15)  # let server bind

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.connect(f"tcp://127.0.0.1:{port}")
    try:
        sock.send_string('{"close": 2000.0}')
        ready = sock.poll(timeout=2000)  # 2s
        assert ready, "No reply from server within 2 seconds"
        reply = sock.recv_string()
        cmd = json.loads(reply)
        assert cmd["action"] == "BUY"
    finally:
        server.stop()
        server.join()
        sock.close(linger=0)
        ctx.term()


def test_handle_non_serializable_reply():
    """_handle catches TypeError from json.dumps on non-serializable command and returns HOLD."""
    import numpy as np

    def numpy_fn(bar_data: dict) -> dict:
        return {"action": "BUY", "lots": np.float32(0.03), "sl_pts": np.float32(22.5),
                "mode": "LIVE", "reason": ""}

    server = ZmqServer(orchestrator_fn=numpy_fn)
    reply = server._handle('{"close": 2000.0}')
    cmd = json.loads(reply)
    assert cmd["action"] == "HOLD"
    assert "orchestrator_error" in cmd["reason"]
