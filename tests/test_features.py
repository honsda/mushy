"""Temporal feature engineering: deltas, slope, time-of-wetness, dew point."""

from __future__ import annotations

import numpy as np
import pytest

from app.models import features
from app.models.fgpi import compute_fgpi

BASE_TS = 1_700_000_000


@pytest.fixture(autouse=True)
def _clear_exposure_cache():
    features.reset_cache()
    yield
    features.reset_cache()


def _seed(db, rows, node="node-test"):
    """rows: [(offset_seconds, T, RH, lux)] -> list of reading ids."""
    ids = []
    for offset, temperature, humidity, lux in rows:
        ids.append(
            db.insert_reading(
                BASE_TS + offset, 1.0, 2.0, node, temperature, humidity, lux
            )
        )
    return ids


def test_returns_exactly_the_declared_features(fresh_db):
    ids = _seed(fresh_db, [(0, 22.0, 85.0, 40.0), (30, 22.5, 87.0, 45.0)])
    result = features.build_features(ids[-1])

    assert set(result) == set(features.FEATURE_NAMES)
    assert len(features.FEATURE_NAMES) == 15
    assert all(isinstance(value, float) for value in result.values())
    assert all(np.isfinite(value) for value in result.values())


def test_dew_point_and_deficit(fresh_db):
    ids = _seed(fresh_db, [(0, 25.0, 60.0, 0.0)])
    result = features.build_features(ids[-1])

    assert result["dew_point"] == pytest.approx(16.7, abs=0.2)
    assert result["T_minus_dew_point"] == pytest.approx(25.0 - result["dew_point"])


def test_missing_previous_reading_zeroes_the_deltas(fresh_db):
    ids = _seed(fresh_db, [(0, 24.0, 90.0, 10.0)])
    result = features.build_features(ids[-1])

    assert result["dT_dt"] == 0.0
    assert result["dRH_dt"] == 0.0
    assert result["dL_dt"] == 0.0
    assert result["RH_slope_60"] == 0.0


def test_deltas_are_per_second(fresh_db):
    ids = _seed(
        fresh_db,
        [(0, 20.0, 80.0, 10.0), (30, 20.5, 82.0, 40.0)],
    )
    result = features.build_features(ids[-1])

    assert result["dT_dt"] == pytest.approx(0.5 / 30, rel=1e-4)
    assert result["dRH_dt"] == pytest.approx(2.0 / 30, rel=1e-4)
    assert result["dL_dt"] == pytest.approx(30.0 / 30, rel=1e-6)


def test_slope_matches_numpy_polyfit(fresh_db):
    rows = [(index * 60, 22.0, 80.0 + index * 0.1, 100.0) for index in range(61)]
    ids = _seed(fresh_db, rows)
    result = features.build_features(ids[-1])

    x = np.asarray([row[0] for row in rows], dtype=float)
    y = np.asarray([row[2] for row in rows], dtype=float)
    expected = float(np.polyfit(x, y, 1)[0])
    assert result["RH_slope_60"] == pytest.approx(expected, rel=0.01)
    assert result["RH_slope_60"] == pytest.approx(0.1 / 60, rel=1e-3)


def test_time_of_wetness_fractions(fresh_db):
    # 24 h at 85 %RH: the whole observed window is wet.
    wet_rows = [(index * 300, 24.0, 85.0, 0.0) for index in range(289)]
    wet = features.build_features(_seed(fresh_db, wet_rows, node="wet")[-1])
    assert wet["frac_above_80_24h"] == pytest.approx(1.0, abs=1e-3)

    dry_rows = [(index * 300, 24.0, 70.0, 0.0) for index in range(289)]
    dry = features.build_features(_seed(fresh_db, dry_rows, node="dry")[-1])
    assert dry["frac_above_80_24h"] == pytest.approx(0.0, abs=1e-3)

    split = [(index * 300, 24.0, 85.0, 0.0) for index in range(145)]
    split += [(43200 + index * 300, 24.0, 70.0, 0.0) for index in range(1, 145)]
    mixed = features.build_features(_seed(fresh_db, split, node="mixed")[-1])
    assert mixed["frac_above_80_24h"] == pytest.approx(0.5, abs=1e-3)


def test_rolling_means_track_the_window(fresh_db):
    rows = [(index * 300, 20.0 + index * 0.01, 85.0, 0.0) for index in range(289)]
    ids = _seed(fresh_db, rows)
    result = features.build_features(ids[-1])

    # 24 h of a slow ramp: the midpoint mean is close to the middle of the span.
    assert result["T_mean_24h"] == pytest.approx(21.44, abs=0.05)
    assert result["RH_mean_24h"] == pytest.approx(85.0, abs=0.01)
    assert result["T_mean_7d"] == pytest.approx(result["T_mean_24h"], abs=0.01)


def test_downtime_is_not_exposure(fresh_db):
    # Two hours apart: one capped interval, not two hours of wetness.
    ids = _seed(fresh_db, [(0, 25.0, 95.0, 0.0), (7200, 25.0, 95.0, 0.0)])
    result = features.build_features(ids[-1])

    # span is the capped interval (300 s), and all of it is wet.
    assert result["frac_above_80_24h"] == pytest.approx(1.0, abs=1e-3)


def test_unknown_reading_raises(fresh_db):
    with pytest.raises(ValueError):
        features.build_features(999_999)


def test_to_vector_follows_feature_order(fresh_db):
    ids = _seed(fresh_db, [(0, 22.0, 85.0, 40.0), (30, 22.0, 86.0, 40.0)])
    result = features.build_features(ids[-1])

    vector = features.to_vector(result)
    assert len(vector) == len(features.FEATURE_NAMES)
    assert vector[0] == pytest.approx(result["T"])
    assert vector[1] == pytest.approx(result["RH"])
    assert vector[features.FEATURE_NAMES.index("dew_point")] == pytest.approx(
        result["dew_point"]
    )


def test_momentum_is_bounded_to_ten_percent(fresh_db):
    base, _ = compute_fgpi(22.0, 70.0, 0.0, curve="spec")
    assert base == pytest.approx(50.0)

    rising, _ = compute_fgpi(22.0, 70.0, 0.0, curve="spec", rh_rate=1.0)
    falling, _ = compute_fgpi(22.0, 70.0, 0.0, curve="spec", rh_rate=-1.0)
    absurd, _ = compute_fgpi(22.0, 70.0, 0.0, curve="spec", rh_rate=1e6)

    assert rising == pytest.approx(base * 1.10, abs=0.02)
    assert falling == pytest.approx(base * 0.90, abs=0.02)
    assert absurd == rising  # clamped, not unbounded


def test_momentum_from_a_stored_reading(fresh_db):
    # Rising RH at 0.001 %RH/s = 3.6 %RH/h -> +7.2 % of the base score.
    rows = [(index * 300, 22.0, 70.0 + index * 0.3, 0.0) for index in range(13)]
    ids = _seed(fresh_db, rows)

    stateless, _ = compute_fgpi(22.0, 73.6, 0.0)  # configured smooth curve
    temporal, _ = compute_fgpi(ids[-1])
    assert temporal > stateless
    assert temporal <= stateless * 1.10
