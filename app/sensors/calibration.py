"""Temperature-dependent relative-humidity correction (Magnus formula).

The DHT22 reports RH at its *own* temperature. When the sensor sits in an
enclosure, near a lamp, or on a warm wall, the air it samples is not the air the
colony sees, and a 3 C bias is worth several %RH:

    es(T)   = 6.112 * exp(17.62 * T / (243.12 + T))        # hPa
    T_true  = T_sensor + temp_offset
    RH_true = RH_measured * es(T_sensor) / es(T_true)

A warmer sensor reads a *lower* RH for the same absolute humidity, so a
`temp_offset` that removes an enclosure bias (negative when the sensor runs
hot) raises the corrected RH back to ambient.

Where the correction is applied
------------------------------
Exactly once, in `app.sensors.apply_calibration()`, on the way into the
database. Every consumer (FGPI, species inference, the temporal features, the
dashboard) then reads one consistent corrected value. Raw rows are never
rewritten in place, and rebuilding features from stored readings cannot
double-correct.

Configuration (config.yaml):

    sensors:
      temp_offset: 0.0              # legacy global offset, still honoured
      calibration:
        <node_id>:
          temp_offset: -2.0         # sensor runs 2 C hot
          rh_offset: 0.0            # optional additive trim after Magnus

Per-node entries override the global offset for that node; unknown nodes fall
back to the global value. Procedure: docs/calibration.md.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger("fungi.calibration")

MAGNUS_A = 17.62
MAGNUS_B = 243.12
MAGNUS_C = 6.112

_MIN_T = -40.0
_MAX_T = 80.0

_lock = threading.Lock()
# (config mtime, node_id) -> {"temp_offset": float, "rh_offset": float}
_offsets_cache: dict[tuple[float | None, str], dict[str, float]] = {}


def saturation_pressure(temperature: float) -> float:
    """Saturation vapour pressure over water in hPa (Magnus/Tetens)."""
    return MAGNUS_C * math.exp((MAGNUS_A * temperature) / (MAGNUS_B + temperature))


def dew_point(temperature: float, humidity: float) -> float:
    """Dew point in degrees C for (T, RH %).

    Clamped to RH >= 1 % so a dry, faulted reading cannot drive the log to
    -inf. At 100 %RH the result is T, which is the definition.
    """
    try:
        t = float(temperature)
        rh = float(humidity)
    except (TypeError, ValueError):
        return 0.0
    if t != t or rh != rh:  # NaN
        return 0.0
    rh = max(1.0, min(100.0, rh))
    alpha = math.log(rh / 100.0) + (MAGNUS_A * t) / (MAGNUS_B + t)
    denominator = MAGNUS_A - alpha
    if abs(denominator) < 1e-9:
        return t
    return (MAGNUS_B * alpha) / denominator


def _config_stamp() -> float | None:
    try:
        from app import BASE_DIR

        raw_path = os.environ.get("FUNGI_CONFIG") or str(BASE_DIR / "config.yaml")
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = BASE_DIR / path
        return path.stat().st_mtime
    except Exception:
        return None


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def offsets_for(node_id: str | None, cfg: dict | None = None) -> dict[str, float]:
    """Per-node offsets, falling back to the global `sensors` block.

    Returns zeros when nothing is configured, so `correct()` is a cheap
    identity on an uncalibrated deployment.
    """
    sensors = ((cfg or {}).get("sensors") or {}) if cfg is not None else None
    if sensors is None:
        stamp = _config_stamp()
        key = (stamp, str(node_id))
        with _lock:
            cached = _offsets_cache.get(key)
        if cached is not None:
            return cached
        try:
            from app import load_config

            sensors = (load_config() or {}).get("sensors") or {}
        except Exception:  # a broken config must never break a sample
            sensors = {}
    else:
        stamp = None

    base = {
        "temp_offset": _float(sensors.get("temp_offset", 0.0), 0.0),
        "rh_offset": _float(sensors.get("humidity_offset", 0.0), 0.0),
    }
    block = sensors.get("calibration") or {}
    entry = block.get(str(node_id)) if isinstance(block, dict) and node_id else None
    if not isinstance(entry, dict):
        entry = block.get("default") if isinstance(block, dict) else None
    if isinstance(entry, dict):
        base["temp_offset"] = _float(entry.get("temp_offset", base["temp_offset"]), base["temp_offset"])
        base["rh_offset"] = _float(entry.get("rh_offset", base["rh_offset"]), base["rh_offset"])

    if stamp is not None:
        with _lock:
            _offsets_cache[(stamp, str(node_id))] = base
    return base


def correct(
    T: float, RH: float, node_id: str | None = None, *, cfg: dict | None = None
) -> tuple[float, float]:
    """Return (T_corrected, RH_corrected) for one sample.

    `node_id` selects `sensors.calibration.<node_id>`; without it only the
    global `sensors.temp_offset` / `humidity_offset` apply. Invalid input is
    passed through rather than raising: a sensor glitch must not kill a sample.
    """
    try:
        temperature = float(T)
        humidity = float(RH)
    except (TypeError, ValueError):
        return T, RH  # type: ignore[return-value]
    if temperature != temperature or humidity != humidity:  # NaN
        return temperature, humidity

    offsets = offsets_for(node_id, cfg)
    temp_offset = offsets["temp_offset"]
    rh_offset = offsets["rh_offset"]
    if temp_offset == 0.0 and rh_offset == 0.0:
        return round(temperature, 2), round(max(0.0, min(100.0, humidity)), 2)

    t_true = max(_MIN_T, min(_MAX_T, temperature + temp_offset))
    rh_true = humidity
    if abs(t_true - temperature) > 1e-9:
        try:
            rh_true = humidity * saturation_pressure(temperature) / saturation_pressure(t_true)
        except (OverflowError, ZeroDivisionError):
            rh_true = humidity
    rh_true = max(0.0, min(100.0, rh_true + rh_offset))
    return round(t_true, 2), round(rh_true, 2)


def describe(node_id: str | None = None) -> dict[str, float]:
    """The offsets in force for a node, for logs and `--check` output."""
    return dict(offsets_for(node_id))
