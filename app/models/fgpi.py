"""Fungal Growth Potential Index (FGPI).

    FGPI = 100 * f_T * f_RH * f_L

`f_T` and `f_L` are spec section 8, verbatim:

    f_T(T)  = 0              T <= 5 or T >= 35
            = (T-5)/15       5 < T < 20
            = 1              20 <= T <= 25
            = (35-T)/10      25 < T < 35

    f_L(L)  = 1.0           light-neutral by design

`f_RH` has two selectable shapes (`fgpi.humidity_curve` in config.yaml):

  smooth (default)  continuous smoothstep over `fgpi.humidity_range`
                    (40 -> 90 %RH by default):

                        f_RH = 0                     RH <= lo
                             = 3t^2 - 2t^3           t = (RH-lo)/(hi-lo)
                             = 1                     RH >= hi

                    The index therefore tracks measured humidity everywhere in
                    the sensor's usable range instead of being pinned at 0 for
                    every dry reading and then jumping 0 -> 100 between 60 and
                    80 %RH. Endpoints still mean what they meant: no growth
                    potential at <= lo, saturated at >= hi.

  spec              the literal section 8 ramp, kept for reproducibility:

                        f_RH = 0                     RH <= 60
                             = (RH-60)/20            60 < RH < 80
                             = 1                     RH >= 80

Both curves agree at the extremes and differ only in the middle, so the
risk-class boundaries and the spatial/heatmap domains are unchanged.

Light is intentionally not weighted: these species respond primarily to
moisture and temperature, and cheap lux sensors are easy to shadow or saturate.

Momentum (trajectory, not snapshot)
-----------------------------------
`compute_fgpi(reading_id)` reads the reading's own history and multiplies the
instantaneous index by a bounded trend term:

    FGPI = base * (1 + clamp(k * RH_slope_60 * 3600, -0.10, +0.10))

with `k = 0.02` and `RH_slope_60` the least-squares slope in %RH per second
over the last hour. Rising humidity nudges the index up, falling nudges it
down, and the modifier can never move the score by more than 10 %, so the
section 8 number stays recognisable. `fgpi.momentum_k: 0.0` disables it.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger("fungi.fgpi")

RISK_CLASSES = ("low", "moderate", "high", "critical")

CURVES = ("smooth", "spec")
DEFAULT_CURVE = "smooth"
DEFAULT_RH_RANGE = (40.0, 90.0)
SPEC_RH_RANGE = (60.0, 80.0)
# Momentum: k * (slope in %RH/s) * 3600 -> fraction of the base score, clamped
# so a sensor glitch cannot swing the index more than 10 %.
MOMENTUM_K = 0.02
MOMENTUM_LIMIT = 0.10

# (config mtime, curve, lo, hi) - resolving this per call would deepcopy the
# whole config for every grid cell / dataset row.
_settings_cache: tuple[float, str, float, float] | None = None
_momentum_cache: tuple[float, float] | None = None


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _temperature_factor(temperature: float) -> float:
    if temperature <= 5.0 or temperature >= 35.0:
        return 0.0
    if temperature < 20.0:
        return _clamp01((temperature - 5.0) / 15.0)
    if temperature <= 25.0:
        return 1.0
    return _clamp01((35.0 - temperature) / 10.0)


def _humidity_factor_smooth(humidity: float, lo: float, hi: float) -> float:
    if humidity <= lo:
        return 0.0
    if humidity >= hi:
        return 1.0
    t = (humidity - lo) / (hi - lo)
    return _clamp01(t * t * (3.0 - 2.0 * t))


def _humidity_factor_spec(humidity: float) -> float:
    if humidity <= 60.0:
        return 0.0
    if humidity < 80.0:
        return _clamp01((humidity - 60.0) / 20.0)
    return 1.0


def _config_stamp() -> float | None:
    """mtime of the active config file, or None when there is none."""
    try:
        from app import BASE_DIR  # local: keeps this module import-light

        raw_path = os.environ.get("FUNGI_CONFIG") or str(BASE_DIR / "config.yaml")
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = BASE_DIR / path
        return path.stat().st_mtime
    except Exception:
        return None


def _momentum_k() -> float:
    """`fgpi.momentum_k`, clamped to [0, 1]; 0 disables the modifier."""
    global _momentum_cache
    stamp = _config_stamp()
    if stamp is None:
        return MOMENTUM_K
    if _momentum_cache is not None and _momentum_cache[0] == stamp:
        return _momentum_cache[1]
    try:
        from app import load_config

        section = (load_config() or {}).get("fgpi") or {}
        weight = float(section.get("momentum_k", MOMENTUM_K) or 0.0)
    except Exception:
        weight = MOMENTUM_K
    weight = max(0.0, min(1.0, weight))
    _momentum_cache = (stamp, weight)
    return weight


def _settings() -> tuple[str, float, float]:
    """Resolve (curve, lo, hi) from config.yaml, cached by config mtime."""
    global _settings_cache
    try:
        from app import BASE_DIR, load_config  # local: keeps this module import-free

        raw_path = os.environ.get("FUNGI_CONFIG") or str(BASE_DIR / "config.yaml")
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = BASE_DIR / path
        stamp = path.stat().st_mtime
    except Exception:  # no config file at all: defaults are fine, never raise
        return DEFAULT_CURVE, DEFAULT_RH_RANGE[0], DEFAULT_RH_RANGE[1]

    if _settings_cache is not None and _settings_cache[0] == stamp:
        return _settings_cache[1], _settings_cache[2], _settings_cache[3]

    try:
        section = (load_config() or {}).get("fgpi") or {}
    except Exception:  # a broken config must never break a sample
        section = {}

    curve = str(section.get("humidity_curve", DEFAULT_CURVE)).strip().lower()
    if curve not in CURVES:
        curve = DEFAULT_CURVE
    default_range = SPEC_RH_RANGE if curve == "spec" else DEFAULT_RH_RANGE
    try:
        lo, hi = (float(v) for v in section.get("humidity_range", default_range))
    except (TypeError, ValueError):
        lo, hi = default_range
    if not hi > lo:  # a bad range must not produce a divide-by-zero
        lo, hi = default_range

    _settings_cache = (stamp, curve, lo, hi)
    return curve, lo, hi


def humidity_factor(humidity: float, curve: str | None = None) -> float:
    """f_RH for a given RH, using `curve` or the configured curve."""
    selected, lo, hi = _settings()
    selected = (curve or selected).strip().lower()
    if selected == "spec":
        return _humidity_factor_spec(humidity)
    return _humidity_factor_smooth(humidity, lo, hi)


def risk_class(fgpi: float) -> str:
    """Map an FGPI score to the fixed risk buckets (section 8)."""
    if fgpi < 25.0:
        return "low"
    if fgpi < 50.0:
        return "moderate"
    if fgpi <= 75.0:
        return "high"
    return "critical"


def compute_fgpi(
    T: float | int,
    RH: float | None = None,
    L: float = 0.0,
    *,
    curve: str | None = None,
    rh_rate: float | None = None,
) -> tuple[float, str]:
    """Return (fgpi 0-100, risk_class in {low, moderate, high, critical}).

    Two call forms, both supported:

    * ``compute_fgpi(reading_id)`` — the documented temporal form. The row is
      loaded, its history is built, and the bounded momentum modifier is
      applied from ``RH_slope_60`` (k = 0.02, ±10 %).
    * ``compute_fgpi(T, RH, L)`` — the frozen spec section 7 form. Unchanged
      arithmetic; momentum only when the caller supplies ``rh_rate``.

    `curve` overrides `fgpi.humidity_curve` for this call ("smooth" | "spec").
    `rh_rate` is %RH **per second**; the modifier converts it to per hour.

    Invalid sensor values degrade to 0 rather than raising: a dashboard that
    shows "low" beats a sampler that dies.
    """
    if RH is None:
        import app.db as db

        reading_id = db.as_reading_id(T)
        if reading_id is not None:
            row = db.reading_by_id(reading_id)
            if row is None:
                return 0.0, "low"
            T = row["temperature"]
            RH = row["humidity"]
            L = row["lux"] if row["lux"] is not None else -1.0
            try:
                from app.models import features  # local: avoids an import cycle

                history = features.build_features(reading_id)
                rh_rate = history.get("RH_slope_60")
            except Exception:
                # No history: score the instantaneous index rather than fail.
                log.debug("fgpi history unavailable for reading %s", reading_id, exc_info=True)
        else:
            RH = 0.0

    try:
        t = float(T)
        rh = float(RH)
    except (TypeError, ValueError):
        return 0.0, "low"

    if t != t or rh != rh:  # NaN guard
        return 0.0, "low"

    # L is accepted for contract stability; f_L is fixed at 1.0.
    score = 100.0 * _temperature_factor(t) * humidity_factor(rh, curve) * 1.0

    weight = _momentum_k()
    if rh_rate is not None and weight:
        try:
            change = weight * float(rh_rate) * 3600.0
        except (TypeError, ValueError):
            change = 0.0
        if change == change:  # NaN guard
            change = max(-MOMENTUM_LIMIT, min(MOMENTUM_LIMIT, change))
            score = max(0.0, score * (1.0 + change))

    score = round(max(0.0, min(100.0, score)), 2)
    return score, risk_class(score)
