#!/usr/bin/env python3
"""30-second sampling daemon: sensors -> FGPI -> species -> SQLite.

Run on the Pi as the fungi-sampler.service unit, or manually:

    python scripts/sample_loop.py                 # hardware mode
    FUNGI_SIMULATE=1 python scripts/sample_loop.py --once   # bench check
    python scripts/sample_loop.py --mobile        # random-walk mobile node

With `sensors.simulate_nodes` configured, a simulated run samples several
synthetic sites per cycle (different temperature/humidity/lux and positions)
so the map and the nodes panel have something worth interpolating.

A sensor failure is logged and skipped; the loop never dies just because the
DHT22 missed a beat. The next cycle retries.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import load_config, simulation_enabled  # noqa: E402
from app.db import init_db  # noqa: E402
from app.pipeline import ingest_sample  # noqa: E402
from app.sensors.dht22 import SensorError, read_temperature_humidity  # noqa: E402
from app.sensors.light import read_lux  # noqa: E402

log = logging.getLogger("fungi.sampler")

MAX_SIMULATED_NODES = 12
DEFAULT_SIMULATED_NODES = 3


def _generated_nodes(count: int, cfg: dict) -> list[dict]:
    """Deterministic set of synthetic sites spread across the configured field.

    This is the portable path: `FUNGI_SIMULATE=1` (or `--simulate`) gives a
    multi-node field on any checkout, with no config edit and no dependency on
    a deployed config.yaml that may predate the feature. Sites walk from warm
    and dry to cool and damp so the layers and risk classes differ.
    """
    count = max(1, min(MAX_SIMULATED_NODES, int(count)))
    spatial = cfg.get("spatial", {})
    x_max = float(spatial.get("x_max", 10.0))
    y_max = float(spatial.get("y_max", 8.0))
    nodes: list[dict] = []
    for index in range(count):
        frac = index / (count - 1) if count > 1 else 0.5
        nodes.append(
            {
                "id": f"sim-{index + 1:02d}",
                "position": (
                    round(x_max * (index + 0.5) / count, 2),
                    round(y_max * (0.3 if index % 2 == 0 else 0.7), 2),
                ),
                "temperature": round(26.0 - 9.0 * frac, 1),
                "humidity": round(68.0 + 27.0 * frac, 1),
                "lux": round(280.0 * (1.0 - frac) + 15.0, 1),
                "wobble": 1.0,
            }
        )
    return nodes


def _initial_position(cfg: dict) -> tuple[float, float] | None:
    raw = cfg.get("spatial", {}).get("fixed_node_position")
    if not raw:
        return None
    try:
        return float(raw[0]), float(raw[1])
    except (TypeError, ValueError, IndexError):
        return None


def _walk(position: tuple[float, float], cfg: dict, rng: random.Random) -> tuple[float, float]:
    spatial = cfg.get("spatial", {})
    x_max = float(spatial.get("x_max", 10.0))
    y_max = float(spatial.get("y_max", 8.0))
    x = min(x_max, max(0.0, position[0] + rng.uniform(-0.6, 0.6)))
    y = min(y_max, max(0.0, position[1] + rng.uniform(-0.6, 0.6)))
    return x, y


def _profile_phase(node_id: str) -> float:
    """Stable per-node phase so two sites never wobble in lockstep."""
    return (sum(ord(ch) for ch in node_id) % 360) * math.pi / 180.0


def _simulated_nodes(cfg: dict, count: int | None = None) -> list[dict]:
    """Bench profiles from `sensors.simulate_nodes`, or generated ones.

    Precedence: an explicit `count` (CLI/env) beats the config list, and the
    config list beats the built-in default. With neither, a simulation run
    gets DEFAULT_SIMULATED_NODES generated sites, so multi-node works straight
    from any checkout. `count=0` keeps the old single-node path.
    """
    if count is not None:
        return _generated_nodes(count, cfg) if count > 0 else []

    raw = cfg.get("sensors", {}).get("simulate_nodes") or []
    if not isinstance(raw, list) or not raw:
        return _generated_nodes(DEFAULT_SIMULATED_NODES, cfg)

    spatial = cfg.get("spatial", {})
    x_max = float(spatial.get("x_max", 10.0))
    y_max = float(spatial.get("y_max", 8.0))
    field_position = _initial_position(cfg)
    entries = [entry for entry in raw[:MAX_SIMULATED_NODES] if isinstance(entry, dict)]

    nodes: list[dict] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        node_id = str(entry.get("id") or f"sim-{index + 1:02d}")[:32]
        if node_id in seen:  # duplicate ids would overwrite each other in the DB
            log.warning("simulate_nodes: duplicate id %r ignored", node_id)
            continue
        seen.add(node_id)

        position = entry.get("position")
        try:
            x = min(x_max, max(0.0, float(position[0])))
            y = min(y_max, max(0.0, float(position[1])))
        except (TypeError, ValueError, IndexError):
            if field_position is not None:
                x, y = field_position
            else:
                x = round(x_max * (index + 1) / (len(entries) + 1), 2)
                y = round(y_max / 2.0, 2)

        try:
            wobble = max(0.0, float(entry.get("wobble", 1.0)))
        except (TypeError, ValueError):
            wobble = 1.0

        nodes.append(
            {
                "id": node_id,
                "position": (x, y),
                "temperature": float(entry.get("temperature", 22.8)),
                "humidity": float(entry.get("humidity", 86.0)),
                "lux": float(entry.get("lux", 180.0)),
                "wobble": wobble,
            }
        )
    return nodes


def _simulated_sample(profile: dict) -> dict:
    """One synthetic sample around a node profile (bench only, not calibration)."""
    now = time.time()
    phase = _profile_phase(profile["id"])
    wobble = profile["wobble"]
    temperature = profile["temperature"] + wobble * (
        1.2 * math.sin(now / 2400.0 + phase) + random.uniform(-0.3, 0.3)
    )
    humidity = profile["humidity"] + wobble * (
        3.0 * math.sin(now / 3100.0 + phase / 2.0) + random.uniform(-1.0, 1.0)
    )
    lux = profile["lux"] * (1.0 + wobble * 0.15 * math.sin(now / 5400.0 + phase))
    return {
        "temperature": round(min(34.0, max(4.0, temperature)), 1),
        "humidity": round(min(99.0, max(30.0, humidity)), 1),
        "lux": round(max(0.0, lux), 1),
    }


def sample_once(
    cfg: dict,
    node_id: str,
    position: tuple[float, float] | None,
    synthetic: dict | None = None,
) -> dict:
    if synthetic is not None:
        reading = {
            "temperature": synthetic["temperature"],
            "humidity": synthetic["humidity"],
        }
        lux = synthetic.get("lux", -1.0)
    else:
        reading = read_temperature_humidity()
        lux = read_lux()

    ts = int(time.time())
    x, y = (position if position is not None else (None, None))

    # Same pipeline as the web ingest and the dashboard simulator: calibrate,
    # store, build history, score FGPI and species. `calibrate=True` here so the
    # correction happens in exactly one place.
    result = ingest_sample(
        cfg,
        reading["temperature"],
        reading["humidity"],
        lux,
        ts=ts,
        x=x,
        y=y,
        node_id=node_id,
    )
    if (result["temperature"], result["humidity"]) != (
        reading["temperature"],
        reading["humidity"],
    ):
        # Visible with `journalctl -u fungi-sampler` at debug level: raw in,
        # corrected out, so a mistyped offset is obvious.
        log.debug(
            "calibrated node %s: T %.2f -> %.2f C, RH %.1f -> %.1f %%",
            node_id,
            reading["temperature"],
            result["temperature"],
            reading["humidity"],
            result["humidity"],
        )

    # Alert from the process that measured it, so a restarted web server cannot
    # swallow a critical event. maybe_alert() never raises.
    try:
        from app.alerts import maybe_alert

        maybe_alert(
            {
                "fgpi": result["fgpi"],
                "risk_class": result["risk_class"],
                "temperature": result["temperature"],
                "humidity": result["humidity"],
                "node_id": node_id,
                "ts": result["ts"],
            },
            cfg,
        )
    except Exception:
        log.exception("alert dispatch failed")

    species = result["species"]
    return {
        "ts": result["ts"],
        "reading_id": result["reading_id"],
        "fgpi_id": result["fgpi_id"],
        "node_id": node_id,
        "temperature": result["temperature"],
        "humidity": result["humidity"],
        "lux": result["lux"],
        "fgpi": result["fgpi"],
        "risk_class": result["risk_class"],
        "top_species": species[0]["species"] if species else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="take one sample and exit")
    parser.add_argument("--simulate", action="store_true", help="use synthetic sensor values")
    parser.add_argument(
        "--simulate-nodes",
        type=int,
        default=None,
        help=(
            "number of synthetic sites (default: sensors.simulate_nodes, else 3);"
            " 0 = single node. Env: FUNGI_SIMULATE_NODES"
        ),
    )
    parser.add_argument("--mobile", action="store_true", help="random-walk spatial coordinates")
    parser.add_argument(
        "--node-id",
        default=os.environ.get("FUNGI_NODE_ID", "pi-01"),
        help="single-node id (ignored when sensors.simulate_nodes is set)",
    )
    parser.add_argument("--interval", type=float, default=None, help="override config interval")
    args = parser.parse_args()

    if args.simulate_nodes is None:
        raw = os.environ.get("FUNGI_SIMULATE_NODES")
        if raw not in (None, ""):
            try:
                args.simulate_nodes = int(raw)
            except ValueError:
                args.simulate_nodes = None

    if args.simulate or args.simulate_nodes is not None:
        os.environ["FUNGI_SIMULATE"] = "1"

    cfg = load_config()
    interval = float(
        args.interval
        if args.interval is not None
        else cfg.get("sampling", {}).get("interval_seconds", 30)
    )
    interval = max(1.0, interval)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # A simulated loop must never masquerade as the deployed node. A stray
    # `FUNGI_SIMULATE=1 sample_loop.py` left running next to the systemd
    # sampler interleaves fake rows with real ones under one node_id, which
    # reads on the dashboard as "the graphs don't update" / "FGPI is 0".
    if simulation_enabled() and args.node_id in {"", "pi-01"}:
        args.node_id = "sim-01"
        log.warning("simulation enabled: logging as node_id=sim-01, not the real node")

    simulated_nodes = (
        _simulated_nodes(cfg, args.simulate_nodes) if simulation_enabled() else []
    )
    if simulated_nodes:
        log.info(
            "simulating %d nodes: %s",
            len(simulated_nodes),
            ", ".join(node["id"] for node in simulated_nodes),
        )

    init_db()

    position = _initial_position(cfg)
    rng = random.Random()
    stop = threading.Event()

    def _stop(_signum, _frame):
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _stop)
        except (ValueError, OSError):
            pass

    failures = 0
    while not stop.is_set():
        try:
            if simulated_nodes:
                batch = [
                    (node["id"], node["position"], _simulated_sample(node))
                    for node in simulated_nodes
                ]
            else:
                batch = [(args.node_id, position, None)]

            for node_id, node_position, synthetic in batch:
                result = sample_once(cfg, node_id, node_position, synthetic=synthetic)
                log.info(
                    "[%s] T=%.1fC RH=%.1f%% lux=%s FGPI=%.1f (%s) top=%s",
                    node_id,
                    result["temperature"],
                    result["humidity"],
                    f"{result['lux']:.1f}"
                    if result["lux"] is not None and result["lux"] >= 0
                    else "n/a",
                    result["fgpi"],
                    result["risk_class"],
                    result["top_species"],
                )
                if args.mobile and node_position is not None:
                    walked = _walk(node_position, cfg, rng)
                    if simulated_nodes:
                        for node in simulated_nodes:
                            if node["id"] == node_id:
                                node["position"] = walked
                    else:
                        position = walked
            failures = 0
        except SensorError as exc:
            failures += 1
            log.warning("sensor failure (%d): %s", failures, exc)
        except Exception:
            failures += 1
            log.exception("sample cycle failed (%d)", failures)

        if args.once:
            return 0 if failures == 0 else 2
        stop.wait(interval)

    log.info("sampler stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
