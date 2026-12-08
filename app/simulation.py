"""Dashboard simulation: synthetic nodes that feed the real predictor.

The simulator is deliberately dumb. It owns no model and computes no score: it
only produces (T, RH, lux) for each configured node and hands them to
`app.pipeline.ingest_sample()`, the same function the Pi's sampler and
`POST /api/ingest` use. Whatever FGPI, risk class and species ranking appear on
the dashboard are therefore the deployment's own predictor answering — swap in
a trained joblib and the simulated readings are scored by it.

Two pieces of state, on purpose:

* nodes live in SQLite (`sim_nodes`), so a configured site survives a restart;
* the run flag lives in this module, so a restart always returns to
  real-sensor mode. A dashboard toggle must never survive a reboot silently.

Threading: one daemon thread per process, started on the first enable and
stopped by the flag. `tick()` is synchronous and exported so tests never sleep.
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from typing import Any

import app.db as db
from app.pipeline import ingest_sample

log = logging.getLogger("fungi.simulation")

DEFAULT_INTERVAL = 5.0
MIN_INTERVAL = 1.0
MAX_INTERVAL = 300.0
MAX_NODES = 8
PREFIX = "sim-"

_lock = threading.RLock()
_enabled = False
_thread: threading.Thread | None = None
_stop = threading.Event()
_last: dict[str, dict[str, Any]] = {}


def interval(cfg: dict | None = None) -> float:
    """Seconds between simulation rounds (`simulation.interval_seconds`)."""
    try:
        from app import load_config

        block = (cfg or load_config() or {}).get("simulation") or {}
        value = float(block.get("interval_seconds", DEFAULT_INTERVAL))
    except Exception:
        value = DEFAULT_INTERVAL
    return max(MIN_INTERVAL, min(MAX_INTERVAL, value))


def max_nodes(cfg: dict | None = None) -> int:
    try:
        from app import load_config

        block = (cfg or load_config() or {}).get("simulation") or {}
        value = int(block.get("max_nodes", MAX_NODES))
    except Exception:
        value = MAX_NODES
    return max(1, min(MAX_NODES, value))


def enabled() -> bool:
    return _enabled


def state(cfg: dict | None = None) -> dict[str, Any]:
    """Everything the panel needs: run flag, cadence, nodes and last outputs."""
    with _lock:
        nodes = db.sim_nodes()
        last = dict(_last)
    return {
        "enabled": _enabled,
        "interval_seconds": interval(cfg),
        "max_nodes": max_nodes(cfg),
        "nodes": nodes,
        "last": last,
    }


def _phase(node_id: str) -> float:
    """Stable per-node phase so two sites never wobble in lockstep."""
    return (sum(ord(ch) for ch in node_id) % 360) * math.pi / 180.0


def sample_for(node: dict, now: float | None = None) -> dict[str, float]:
    """One synthetic sample around a node profile.

    `wobble = 0` reproduces the configured values exactly, which is what makes
    the panel's "set a value, watch the predictor answer" workflow legible.
    """
    now = time.time() if now is None else now
    phase = _phase(str(node["node_id"]))
    wobble = max(0.0, float(node.get("wobble") or 0.0))
    temperature = float(node["temperature"]) + wobble * (
        1.2 * math.sin(now / 2400.0 + phase) + random.uniform(-0.3, 0.3)
    )
    humidity = float(node["humidity"]) + wobble * (
        3.0 * math.sin(now / 3100.0 + phase / 2.0) + random.uniform(-1.0, 1.0)
    )
    lux = float(node.get("lux") or 0.0) * (
        1.0 + wobble * 0.15 * math.sin(now / 5400.0 + phase)
    )
    return {
        "temperature": round(min(80.0, max(-40.0, temperature)), 1),
        "humidity": round(min(100.0, max(0.0, humidity)), 1),
        "lux": round(max(0.0, lux), 1),
    }


def tick(cfg: dict | None = None) -> list[dict[str, Any]]:
    """Write one sample per enabled node. Returns the per-node results.

    Called by the thread once per interval and directly by tests. Failures are
    per node: one bad profile must not stop the other nodes or the loop.
    """
    results: list[dict[str, Any]] = []
    for node in db.sim_nodes():
        if not node.get("enabled", 1):
            continue
        sample = sample_for(node)
        try:
            result = ingest_sample(
                cfg,
                sample["temperature"],
                sample["humidity"],
                sample["lux"],
                x=node.get("x"),
                y=node.get("y"),
                node_id=str(node["node_id"]),
            )
        except Exception:
            log.exception("simulation sample failed for %s", node["node_id"])
            continue
        results.append(result)
        with _lock:
            _last[str(node["node_id"])] = {
                "ts": result["ts"],
                "temperature": result["temperature"],
                "humidity": result["humidity"],
                "lux": result["lux"],
                "fgpi": result["fgpi"],
                "risk_class": result["risk_class"],
                "species": (result["species"] or [{}])[0].get("species", ""),
                "confidence": (result["species"] or [{}])[0].get("confidence", ""),
            }
    return results


def _loop(stop: threading.Event, cadence: float) -> None:
    while not stop.wait(cadence):
        try:
            tick()
        except Exception:  # a broken config must not kill the loop
            log.exception("simulation round failed")


def set_enabled(value: bool, cfg: dict | None = None) -> dict[str, Any]:
    """Turn the simulator on/off and return the new state."""
    global _enabled, _thread
    with _lock:
        wanted = bool(value)
        if wanted == _enabled:
            return state(cfg)
        _enabled = wanted
        if wanted:
            _stop.clear()
            _thread = threading.Thread(
                target=_loop,
                args=(_stop, interval(cfg)),
                name="fungi-simulation",
                daemon=True,
            )
            _thread.start()
            log.info("simulation enabled (%.0f s cadence)", interval(cfg))
        else:
            _stop.set()
            _thread = None
            log.info("simulation disabled")
        return state(cfg)


def reset() -> None:
    """Stop the loop and forget cached outputs (tests, and after a DB prune)."""
    global _enabled, _thread
    with _lock:
        _enabled = False
        _stop.set()
        _thread = None
        _last.clear()
