"""reading_id inference: temporal vector shape, ranking, confidence, calibration."""

from __future__ import annotations

import pytest

import app.models.species as species
from app.models import features

BASE_TS = 1_700_000_000


def _seed(db, rows, node="temporal"):
    ids = []
    for offset, temperature, humidity, lux in rows:
        ids.append(
            db.insert_reading(
                BASE_TS + offset, 1.0, 2.0, node, temperature, humidity, lux
            )
        )
    return ids


def _history(db, node="temporal"):
    rows = [(index * 300, 23.0, 88.0, 40.0) for index in range(13)]
    return _seed(db, rows, node)


def test_predict_species_accepts_a_reading_id(fresh_db):
    ids = _history(fresh_db)
    ranked = species.predict_species(ids[-1])

    assert len(ranked) == 5
    scores = [entry["suitability"] for entry in ranked]
    assert scores == sorted(scores, reverse=True)
    assert all(entry["confidence"] in {"low", "medium", "high"} for entry in ranked)


def test_frozen_positional_form_still_works(fresh_db):
    stateless = species.predict_species(24.0, 90.0, 50.0)
    assert len(stateless) == 5
    # A non-integer first argument with no RH is nonsense, not a reading id.
    assert species.predict_species("x", None)


def test_temporal_model_gets_the_full_vector(fresh_db, monkeypatch):
    class FakeModel:
        n_features_in_ = len(features.FEATURE_NAMES)
        classes_ = ["Aspergillus versicolor", "Aspergillus niger"]

        def predict_proba(self, rows):
            assert len(rows) == 1
            assert len(rows[0]) == self.n_features_in_
            return [[0.7, 0.3]]

    monkeypatch.setattr(species, "_load_model", lambda: FakeModel())
    monkeypatch.setattr(species, "_sgd_proba", lambda *_a, **_k: None)
    monkeypatch.setattr(species, "_meta", lambda: {})

    ranked = species.predict_species(_history(fresh_db)[-1])
    assert [entry["species"] for entry in ranked] == [
        "Aspergillus versicolor",
        "Aspergillus niger",
    ]
    assert all(entry["confidence"] == "high" for entry in ranked)


def test_temporal_model_without_history_falls_back(fresh_db, monkeypatch):
    """Scoring a zero vector would be worse than the parametric curves."""

    class FakeModel:
        n_features_in_ = len(features.FEATURE_NAMES)
        classes_ = ["Aspergillus versicolor", "Aspergillus niger"]

        def predict_proba(self, rows):  # pragma: no cover - must not be called
            raise AssertionError("temporal model must not score without history")

    monkeypatch.setattr(species, "_load_model", lambda: FakeModel())
    monkeypatch.setattr(species, "_sgd_proba", lambda *_a, **_k: None)

    ranked = species.predict_species(24.0, 90.0, 50.0)
    assert len(ranked) == 5


def test_confidence_is_low_when_a_feature_is_outside_the_training_range(
    fresh_db, monkeypatch
):
    class FakeModel:
        n_features_in_ = len(features.FEATURE_NAMES)
        classes_ = ["Aspergillus versicolor"]

        def predict_proba(self, rows):
            return [[1.0]]

    ranges = {name: [0.0, 1.0] for name in features.FEATURE_NAMES}
    ranges["T"] = [10.0, 20.0]  # the reading is 23 C -> outside
    monkeypatch.setattr(species, "_load_model", lambda: FakeModel())
    monkeypatch.setattr(species, "_sgd_proba", lambda *_a, **_k: None)
    monkeypatch.setattr(species, "_meta", lambda: {"feature_ranges": ranges})

    ranked = species.predict_species(_history(fresh_db)[-1])
    assert ranked[0]["confidence"] == "low"


def test_temperature_scale_identity_and_direction():
    assert species.temperature_scale([0.7, 0.3], 1.0) == [0.7, 0.3]

    softened = species.temperature_scale([0.9, 0.1], 3.0)
    assert sum(softened) == pytest.approx(1.0)
    assert softened[0] < 0.9

    sharpened = species.temperature_scale([0.6, 0.4], 0.5)
    assert sharpened[0] > 0.6


def test_fit_temperature_softens_an_overconfident_model():
    result = species.fit_temperature(
        [[0.99, 0.01], [0.99, 0.01], [0.98, 0.02]],
        ["b", "b", "b"],
        ["a", "b"],
    )
    assert result["temperature"] >= 2.0
    assert result["nll"] < 4.0
    assert result["rows"] == 3


def test_confidence_for_keeps_working(fresh_db):
    assert species.confidence_for("Aspergillus versicolor", 24.0, 90.0, 50.0) in {
        "low",
        "medium",
        "high",
    }


def test_loaded_model_is_serial_for_single_row_inference(monkeypatch, tmp_path):
    """A parallel forest only pays thread startup when scoring one row."""

    class FakeModel:
        n_jobs = -1

    model = FakeModel()
    path = tmp_path / "fake.joblib"
    path.write_bytes(b"not really a model")

    import joblib

    monkeypatch.setattr(species, "_model_path", lambda: path)
    monkeypatch.setattr(species, "_model_cache", None)
    monkeypatch.setattr(joblib, "load", lambda _path: model)

    assert species._load_model() is model
    assert model.n_jobs == 1


def test_xgboost_numeric_classes_are_mapped_back_to_species(monkeypatch):
    """XGBoost fits on encoded ints; the dashboard must not show "0"."""

    class FakeModel:
        n_features_in_ = 3
        classes_ = [0, 1]

        def predict_proba(self, rows):
            return [[0.2, 0.8]]

    monkeypatch.setattr(species, "_load_model", lambda: FakeModel())
    monkeypatch.setattr(species, "_sgd_proba", lambda *_a, **_k: None)
    monkeypatch.setattr(
        species,
        "_meta",
        lambda: {"classes": ["Aspergillus niger", "Stachybotrys chartarum"]},
    )

    ranked = species.predict_species(24.0, 90.0, 50.0)
    assert [entry["species"] for entry in ranked] == [
        "Stachybotrys chartarum",
        "Aspergillus niger",
    ]
    assert ranked[0]["suitability"] == pytest.approx(0.8)
