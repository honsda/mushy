#!/usr/bin/env python3
"""Read the Pi's sensors once and print the calibrated sample.

Same code path as the sampler (drivers -> calibration -> clamped output), so
what this prints is exactly what lands in the database.

    python scripts/sensors_once.py              # real hardware
    FUNGI_SIMULATE=1 python scripts/sensors_once.py   # bench, no hardware

Exit codes: 0 = T/RH read, 1 = temperature/humidity failed, 2 = config error.
Lux is optional by contract: `-1.0` means "unavailable", not a failure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import load_config, simulation_enabled  # noqa: E402
from app.sensors import apply_calibration  # noqa: E402
from app.sensors.dht22 import SensorError, read_temperature_humidity  # noqa: E402
from app.sensors.light import read_lux  # noqa: E402


def main() -> int:
    try:
        cfg = load_config()
    except Exception as exc:  # bad YAML / missing file
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    node_id = str(cfg.get("node_id") or "pi-01")
    try:
        th = read_temperature_humidity()
    except SensorError as exc:
        print(f"sensor error: {exc}", file=sys.stderr)
        return 1

    temperature, humidity, lux = apply_calibration(
        cfg, th["temperature"], th["humidity"], read_lux(), node_id
    )
    print(
        json.dumps(
            {
                "node_id": node_id,
                "temperature": temperature,
                "humidity": humidity,
                "lux": lux,
                "simulated": simulation_enabled(),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())