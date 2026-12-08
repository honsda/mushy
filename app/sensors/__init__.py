"""Hardware sensor drivers and the shared calibration step."""

from __future__ import annotations

from app.sensors import calibration


def apply_calibration(
    cfg: dict | None,
    temperature: float,
    humidity: float,
    lux: float,
    node_id: str | None = None,
) -> tuple[float, float, float]:
    """Apply the configured calibration to one sample.

    Offsets live in `config.yaml` under `sensors` (global) and
    `sensors.calibration.<node_id>` (per node), so calibration survives a
    reinstall and is visible in one place. Temperature and humidity go through
    the Magnus correction in `app.sensors.calibration`, which is also where the
    per-node offsets are read; the result is clamped to physical ranges so a
    mistyped offset cannot poison FGPI.

    This runs once, on the way into the database. Stored readings are therefore
    already corrected and no downstream consumer re-applies the correction.
    """
    adjusted_t, adjusted_rh = calibration.correct(
        temperature, humidity, node_id, cfg=cfg
    )

    sensors = (cfg or {}).get("sensors", {}) if cfg else {}
    try:
        lux_scale = float(sensors.get("lux_scale", 1.0) or 1.0)
    except (TypeError, ValueError):
        lux_scale = 1.0

    adjusted_lux = float(lux) if lux is not None else -1.0
    if adjusted_lux >= 0 and lux_scale > 0:
        adjusted_lux = adjusted_lux * lux_scale
    return adjusted_t, adjusted_rh, round(adjusted_lux, 1)
