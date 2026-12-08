"""One ingest pipeline for every writer.

A sample can arrive from three places — the systemd sampler, `POST /api/ingest`,
or the dashboard simulator — and all three must be scored by exactly the same
code, or a demo can produce numbers the Pi would never produce. This module is
that single path:

    calibrate -> insert reading -> build features -> FGPI -> species -> persist

The caller supplies raw sensor values only. Nothing here decides what the
sample *means*; `compute_fgpi()` and `predict_species()` do, with whichever
model the deployment has installed. That is what makes the simulator honest:
it feeds inputs, the predictor answers.

Alert dispatch stays in the HTTP route on purpose. The sampler has never sent
alerts, and a simulation session must not page anyone.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import app.db as db
from app.sensors import apply_calibration

log = logging.getLogger("fungi.pipeline")


def ingest_sample(
    cfg: dict | None,
    temperature: float,
    humidity: float,
    lux: float | None,
    *,
    ts: int | None = None,
    x: float | None = None,
    y: float | None = None,
    node_id: str | None = None,
    calibrate: bool = True,
) -> dict[str, Any]:
    """Store one sample and return its reading, FGPI and species rows.

    `calibrate=False` is for callers that already applied the correction (the
    sampler does, so it can log the raw values); everything else calibrates
    here, once, before the row is written.
    """
    from app.models import features as feature_engine
    from app.models.fgpi import compute_fgpi
    from app.models.species import predict_species

    timestamp = int(ts if ts is not None else time.time())
    if calibrate:
        temperature, humidity, lux = apply_calibration(
            cfg, temperature, humidity, lux, node_id
        )

    reading_id = db.insert_reading(
        timestamp, x, y, node_id, temperature, humidity, lux
    )

    # Temporal context for this node. A feature failure must never drop an
    # otherwise valid sample, so the stateless path is the fallback.
    history = None
    try:
        if feature_engine.enabled():
            history = feature_engine.build_features(reading_id)
    except Exception:
        log.debug("feature build failed for reading %s", reading_id, exc_info=True)

    # One feature build per sample, shared by FGPI and species. `RH_slope_60` is
    # %RH per second, which is what the bounded momentum term expects.
    score, risk = compute_fgpi(
        temperature,
        humidity,
        lux if lux is not None else -1.0,
        rh_rate=history.get("RH_slope_60") if history else None,
    )
    species = predict_species(
        temperature, humidity, lux if lux is not None else -1.0, history=history
    )

    fgpi_id = db.insert_fgpi(reading_id, timestamp, score, risk)
    db.insert_species_predictions(fgpi_id, species)

    return {
        "reading_id": reading_id,
        "fgpi_id": fgpi_id,
        "ts": timestamp,
        "temperature": temperature,
        "humidity": humidity,
        "lux": lux,
        "node_id": node_id,
        "fgpi": score,
        "risk_class": risk,
        "species": species,
    }
