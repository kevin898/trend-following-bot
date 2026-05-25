# scripts/run_server.py
"""CLI to start the ZeroMQ trading server.

Usage:
    python scripts/run_server.py
    python scripts/run_server.py --port 5555 --paper-mode
    python scripts/run_server.py --help

Loads champion LSTM + PPO + HMM from registry directories, creates
RiskManager and Orchestrator, then starts the ZeroMQ REP server.
ASCII-only strings (Windows UnicodeEncodeError prevention).
"""
from __future__ import annotations

import click

from src.utils.logging import get_logger

log = get_logger(__name__)


@click.command()
@click.option(
    "--lstm-registry",
    default="data/models/registry",
    show_default=True,
    type=click.Path(),
    help="LSTM ModelRegistry directory",
)
@click.option(
    "--ppo-registry",
    default="data/models/ppo_registry",
    show_default=True,
    type=click.Path(),
    help="PPO PPORegistry directory",
)
@click.option(
    "--hmm-path",
    default="data/models/hmm_regime.pkl",
    show_default=True,
    type=click.Path(),
    help="HMMRegimeDetector .pkl file (optional)",
)
@click.option("--port", default=5555, show_default=True, type=int, help="ZMQ REP port")
@click.option(
    "--initial-equity",
    default=10_000.0,
    show_default=True,
    type=float,
    help="Starting equity for RiskManager tracking",
)
@click.option(
    "--paper-mode",
    is_flag=True,
    default=False,
    help="Start in PAPER mode (signals logged, no real orders sent to EA)",
)
@click.option(
    "--seq-len",
    default=60,
    show_default=True,
    type=int,
    help="LSTM window length (must match training)",
)
def cli(
    lstm_registry: str,
    ppo_registry: str,
    hmm_path: str,
    port: int,
    initial_equity: float,
    paper_mode: bool,
    seq_len: int,
) -> None:
    """Start the ZeroMQ trading server.

    MT5 EA connects as REQ client; each M15 bar triggers LSTM + PPO inference
    and returns a trade command (BUY/SELL/CLOSE/HOLD).
    """
    log.info(f"Starting trading server on port {port}")

    from src.risk.risk_manager import RiskManager
    from src.server.orchestrator import Orchestrator
    from src.server.zmq_server import ZmqServer

    risk_manager = RiskManager(initial_equity=initial_equity)
    if paper_mode:
        risk_manager.mode = "PAPER"  # type: ignore[assignment]
        log.info("PAPER mode: signals logged but no real orders sent to EA")

    log.info("Loading champion LSTM + PPO + HMM models...")
    orch = Orchestrator.from_registry_dirs(
        lstm_registry_dir=lstm_registry,
        ppo_registry_dir=ppo_registry,
        hmm_path=hmm_path,
        risk_manager=risk_manager,
        seq_len=seq_len,
    )

    server = ZmqServer(
        orchestrator_fn=orch.process_bar,
        bind_addr=f"tcp://*:{port}",
    )

    log.info(f"Server ready. Mode: {risk_manager.mode}. Waiting for MT5 EA on port {port}...")
    server.start(block=True)


if __name__ == "__main__":
    cli()
