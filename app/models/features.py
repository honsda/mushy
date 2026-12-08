"""Temporal feature engineering for FGPI and species inference.

Fungal growth responds to the *history* of the environment, not to a single
sample. IEA Annex 14 ties risk to the duration of exposure above a humidity
threshold (time-of-wetness), and models that see lags, trends and cumulative
exposure outperform the same models fed one instantaneous reading.

`build_features(reading_id)` returns exactly the keys in `FEATURE_NAMES`:

  state          T, RH, L
  deltas         dT_dt, dRH_dt, dL_dt            per second
  trend          RH_slope_60                     least-squares, per second
  time-of-wetness frac_above_80_24h, frac_above_80_7d
  history means  T_mean_24h, RH_mean_24h, T_mean_7d, RH_mean_7d
  condensation   dew_point, T_minus_dew_point

Units are deliberate: per-second deltas are what the FGPI momentum term
multiplies by 3600 to get %RH per hour, and the fraction-of-time features are
dimensionless so they survive a sampling-cadence change.

Calibration is *not* re-applied here. `app.sensors.apply_calibration()` runs
once at ingest, so the stored rows this module reads are already corrected;
applying the Magnus correction a second time would double-correct them.

Cost: one indexed query for the ≤lookback ring buffer, one incremental scan for
the 7-day exposure window (cached per node, so steady state is a single new
row), and O(1) arithmetic. Measured ~7 ms per reading warm, ~70 ms for the
first call after a restart.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any

from app import load_config
from app.sensors.calibration import dew_point

log = logging.getLogger("fungi.features")

DEFAULT_LOOKBACK = 120
SLOPE_WINDOW = 60 * 60
WINDOW_24H = 24 * 3600
WINDOW_7D = 7 * 24 * 3600
DEFAULT_CUMULATIVE_DAYS = 7.0
DEFAULT_RH_THRESHOLD = 80.0
DEFAULT_MAX_GAP = 300.0
DARK_LUX = 10.0  # kept for the light features that use a lux floor

# Ordered model vector. Do not reorder: joblib models store the column order
# they were fitted on, and `to_vector()` must match it exactly.
FEATURE_NAMES = [
    "T",
    "RH",
    "L",
    "dT_dt",
    "dRH_dt",
    "dL_dt",
    "RH_slope_60",
    "frac_above_80_24h",
    "frac_above_80_7d",
    "T_mean_24h",
    "RH_mean_24h",
    "T_mean_7d",
    "RH_mean_7d",
    "dew_point",
    "T_minus_dew_point",
]

_lock = threading.Lock()
_EXPOSURE_CACHE: dict[Any, dict] = {}


def config() -> dict:
    """The `features` block, or {} when the deployment has no such section."""
    try:
        section = load_config().get("features") or {}
    except Exception:  # a broken config must never break inference
        return {}
    return section if isinstance(section, dict) else {}


def enabled() -> bool:
    """Whether callers should pay for history (models may still be 3-feature)."""
    return bool(config().get("enabled", True))


def _number(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return number


def _lux(value: Any) -> float:
    """Missing light (-1) is treated as 0 for the model, never as -1."""
    number = _number(value, -1.0)
    return 0.0 if number < 0 else number


def _slope(points: list[tuple[int, float]]) -> float:
    """Least-squares slope in units per second over [(ts, value), ...]."""
    if len(points) < 2:
        return 0.0
    base = points[0][0]
    xs = [float(ts - base) for ts, _ in points]
    ys = [value for _, value in points]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator <= 0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denominator


def _interval(previous: dict, current: dict, max_gap: float) -> float:
    """Seconds between two samples, capped so downtime is not exposure."""
    return min(max_gap, max(0.0, float(current["ts"] - previous["ts"])))


def _new_state() -> dict:
    return {
        "until": 0,
        "last": None,
        "entries": [],  # (start_ts, seconds, wet_seconds, T*seconds, RH*seconds)
        "head7": 0,
        "head24": 0,
        "wet7": 0.0,
        "t7": 0.0,
        "rh7": 0.0,
        "span7": 0.0,
        "wet24": 0.0,
        "t24": 0.0,
        "rh24": 0.0,
        "span24": 0.0,
    }


def _add_sums(state: dict, suffix: str, entry: tuple) -> None:
    _, seconds, wet, t_seconds, rh_seconds = entry
    state["wet" + suffix] += wet
    state["t" + suffix] += t_seconds
    state["rh" + suffix] += rh_seconds
    state["span" + suffix] += seconds


def _sub_sums(state: dict, suffix: str, entry: tuple) -> None:
    _, seconds, wet, t_seconds, rh_seconds = entry
    state["wet" + suffix] -= wet
    state["t" + suffix] -= t_seconds
    state["rh" + suffix] -= rh_seconds
    state["span" + suffix] -= seconds


def _accumulate(state: dict, row: dict, rh_threshold: float, max_gap: float) -> None:
    """Add the interval ending at `row` to both rolling windows.

    The trapezoid midpoint decides wetness, so a single 95 %RH spike between
    two dry samples contributes half an interval rather than a full one.
    """
    previous = state["last"]
    state["last"] = row
    state["until"] = max(state["until"], int(row["ts"]))
    if previous is None:
        return
    seconds = _interval(previous, row, max_gap)
    if seconds <= 0:
        return
    midpoint_rh = (_number(previous["humidity"]) + _number(row["humidity"])) / 2.0
    midpoint_t = (_number(previous["temperature"]) + _number(row["temperature"])) / 2.0
    wet = seconds if midpoint_rh >= rh_threshold else 0.0
    entry = (int(previous["ts"]), seconds, wet, midpoint_t * seconds, midpoint_rh * seconds)
    state["entries"].append(entry)
    _add_sums(state, "7", entry)
    _add_sums(state, "24", entry)


def _trim(state: dict, until_ts: int, suffix: str, head: str, window: int) -> None:
    """Drop intervals that start before the window; O(1) amortised per row."""
    entries = state["entries"]
    index = state[head]
    cutoff = until_ts - window
    while index < len(entries) and entries[index][0] < cutoff:
        _sub_sums(state, suffix, entries[index])
        index += 1
    state[head] = index


def _exposure(
    node_id: Any,
    until_ts: int,
    *,
    rh_threshold: float,
    window_seconds: int,
    max_gap: float,
    use_cache: bool = True,
) -> dict[str, float]:
    """Rolling wetness fractions and means for one node up to `until_ts`."""
    import app.db as db

    with _lock:
        state = _EXPOSURE_CACHE.get(node_id) if use_cache else None
        # Only a backfilled (older) reading invalidates the cache; both windows
        # are maintained incrementally by _trim().
        fresh = state is None or until_ts < state["until"]
        if fresh:
            state = _new_state()
            start, exclusive = until_ts - window_seconds, False
        else:
            start, exclusive = state["until"], True

        rows = db.readings_between(node_id, start, until_ts)
        if exclusive:
            rows = [row for row in rows if int(row["ts"]) > start]
        for row in rows:
            _accumulate(state, row, rh_threshold, max_gap)
        if state["last"] is None:
            state["until"] = until_ts
        _trim(state, until_ts, "7", "head7", window_seconds)
        _trim(state, until_ts, "24", "head24", WINDOW_24H)

        if state["head7"] > 4096:  # bound memory on a long-running sampler
            drop = state["head7"]
            del state["entries"][:drop]
            state["head7"] = 0
            state["head24"] = max(0, state["head24"] - drop)
        if use_cache:
            _EXPOSURE_CACHE[node_id] = state

        span7 = state["span7"]
        span24 = state["span24"]
        return {
            "span24": span24,
            "span7": span7,
            "frac_above_80_24h": (state["wet24"] / span24) if span24 > 0 else 0.0,
            "frac_above_80_7d": (state["wet7"] / span7) if span7 > 0 else 0.0,
            "T_mean_24h": (state["t24"] / span24) if span24 > 0 else 0.0,
            "RH_mean_24h": (state["rh24"] / span24) if span24 > 0 else 0.0,
            "T_mean_7d": (state["t7"] / span7) if span7 > 0 else 0.0,
            "RH_mean_7d": (state["rh7"] / span7) if span7 > 0 else 0.0,
        }


def build_features(
    reading_id: int, lookback_readings: int | None = None, *, use_cache: bool = True
) -> dict[str, float]:
    """Feature dict for one stored reading (its own row included).

    Raises ValueError when the reading does not exist, so callers can fall back
    to the stateless path instead of silently scoring a zero vector.
    """
    import app.db as db

    row = db.reading_by_id(reading_id)
    if row is None:
        raise ValueError(f"unknown reading_id {reading_id}")

    section = config()
    lookback = int(lookback_readings or section.get("lookback_readings", DEFAULT_LOOKBACK))
    lookback = max(2, min(2000, lookback))
    rh_threshold = _number(
        section.get("rh_threshold", DEFAULT_RH_THRESHOLD), DEFAULT_RH_THRESHOLD
    )
    days = _number(
        section.get("cumulative_window_days", DEFAULT_CUMULATIVE_DAYS),
        DEFAULT_CUMULATIVE_DAYS,
    )
    window = int(max(1.0, days) * 86400)
    max_gap = _number(section.get("max_gap_seconds", DEFAULT_MAX_GAP), DEFAULT_MAX_GAP)

    node_id = row.get("node_id")
    rows = db.readings_for_features(node_id, int(row["ts"]), lookback)
    if not rows or int(rows[-1]["ts"]) != int(row["ts"]):
        # Out-of-order or pruned history: the current row is still valid input.
        rows = [row]

    ts = int(row["ts"])
    current_t = _number(row["temperature"])
    current_rh = _number(row["humidity"])
    current_l = _lux(row.get("lux"))

    previous = rows[-2] if len(rows) > 1 else None
    if previous is not None:
        seconds = _interval(previous, row, max_gap) or 1.0
        dt_dt = (current_t - _number(previous["temperature"])) / seconds
        drh_dt = (current_rh - _number(previous["humidity"])) / seconds
        dl_dt = (current_l - _lux(previous.get("lux"))) / seconds
    else:
        # Missing previous reading: deltas are zero, never an exception.
        dt_dt = drh_dt = dl_dt = 0.0

    slope_rows = [
        entry for entry in rows if int(entry["ts"]) >= ts - SLOPE_WINDOW
    ]
    rh_slope = _slope(
        [(int(entry["ts"]), _number(entry["humidity"])) for entry in slope_rows]
    )

    exposure = _exposure(
        node_id,
        ts,
        rh_threshold=rh_threshold,
        window_seconds=window,
        max_gap=max_gap,
        use_cache=use_cache,
    )

    dew = dew_point(current_t, current_rh)
    features = {
        "T": current_t,
        "RH": current_rh,
        "L": current_l,
        "dT_dt": dt_dt,
        "dRH_dt": drh_dt,
        "dL_dt": dl_dt,
        "RH_slope_60": rh_slope,
        "frac_above_80_24h": exposure["frac_above_80_24h"],
        "frac_above_80_7d": exposure["frac_above_80_7d"],
        "T_mean_24h": exposure["T_mean_24h"] if exposure["span24"] > 0 else current_t,
        "RH_mean_24h": exposure["RH_mean_24h"] if exposure["span24"] > 0 else current_rh,
        "T_mean_7d": exposure["T_mean_7d"] if exposure["span7"] > 0 else current_t,
        "RH_mean_7d": exposure["RH_mean_7d"] if exposure["span7"] > 0 else current_rh,
        "dew_point": dew,
        "T_minus_dew_point": current_t - dew,
    }
    return {name: round(_finite(value), 6) for name, value in features.items()}


def _finite(value: float) -> float:
    """Round-trip guard: a NaN/inf must never reach a model or a JSON body."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return number


def to_vector(features: dict[str, float]) -> list[float]:
    """Ordered model input; missing keys degrade to 0 rather than raising."""
    return [_number(features.get(name), 0.0) for name in FEATURE_NAMES]


# Backwards-compatible alias for the earlier name.
vector = to_vector


def reset_cache() -> None:
    """Drop the per-node exposure cache (tests, and after a DB prune)."""
    with _lock:
        _EXPOSURE_CACHE.clear()


def describe() -> dict:
    """Small status dict for logs and introspection."""
    section = config()
    return {
        "enabled": enabled(),
        "lookback_readings": int(section.get("lookback_readings", DEFAULT_LOOKBACK)),
        "rh_threshold": _number(section.get("rh_threshold", DEFAULT_RH_THRESHOLD)),
        "cumulative_window_days": _number(
            section.get("cumulative_window_days", DEFAULT_CUMULATIVE_DAYS)
        ),
        "features": list(FEATURE_NAMES),
    }
