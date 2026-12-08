"""Magnus RH correction: identity at zero offset, absolute humidity preserved."""

from __future__ import annotations

import pytest

from app.sensors import apply_calibration
from app.sensors import calibration


def test_zero_offset_is_identity():
    assert calibration.correct(24.0, 65.0) == (24.0, 65.0)
    assert calibration.correct(24.0, 65.0, "node-a") == (24.0, 65.0)


def test_apply_calibration_is_identity_without_config():
    t, rh, lux = apply_calibration({}, 24.0, 65.0, 120.0, "node-a")
    assert (t, rh, lux) == (24.0, 65.0, 120.0)


def test_warm_sensor_bias_raises_corrected_humidity():
    """A sensor reading 2 C hot reports dry air; correcting restores ambient RH."""
    cfg = {"sensors": {"calibration": {"node-hot": {"temp_offset": -2.0}}}}
    t_true, rh_true = calibration.correct(27.0, 60.0, "node-hot", cfg=cfg)

    assert t_true == pytest.approx(25.0)
    # Absolute humidity is conserved: es(Ts)*RHs == es(Tt)*RHt.
    absolute = calibration.saturation_pressure(27.0) * 0.60
    assert calibration.saturation_pressure(t_true) * (rh_true / 100.0) == pytest.approx(
        absolute, rel=1e-4
    )
    assert rh_true > 60.0


def test_per_node_offsets_do_not_leak_to_other_nodes():
    cfg = {
        "sensors": {
            "temp_offset": 0.0,
            "calibration": {"damp": {"temp_offset": -1.5}},
        }
    }
    assert calibration.correct(22.0, 80.0, "damp", cfg=cfg)[0] == pytest.approx(20.5)
    assert calibration.correct(22.0, 80.0, "dry", cfg=cfg) == (22.0, 80.0)


def test_magnus_dew_point_reference_value():
    # T=25 C, RH=60 % -> Td ~= 16.7 C (Magnus/Tetens).
    assert calibration.dew_point(25.0, 60.0) == pytest.approx(16.7, abs=0.2)


def test_dew_point_is_temperature_at_saturation():
    assert calibration.dew_point(18.0, 100.0) == pytest.approx(18.0, abs=1e-6)
    assert calibration.dew_point(18.0, 1.0) < 0.0


def test_outputs_stay_physical():
    cfg = {"sensors": {"calibration": {"x": {"temp_offset": 200.0, "rh_offset": 50.0}}}}
    t_true, rh_true = calibration.correct(20.0, 90.0, "x", cfg=cfg)
    assert -40.0 <= t_true <= 80.0
    assert 0.0 <= rh_true <= 100.0


def test_invalid_input_passes_through_without_raising():
    assert calibration.correct("nonsense", 60.0) == ("nonsense", 60.0)
