"""Dashboard simulation: toggle, node CRUD, and the real pipeline underneath."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import app.db as db
import app.simulation as simulation
from app.schemas import ValidationError, validate_sim_node

ROOT = Path(__file__).resolve().parent.parent
AUTH = {"Authorization": "Bearer test-token"}
SAME_ORIGIN = {"Origin": "http://localhost"}


@pytest.fixture(autouse=True)
def _clean_simulation():
    simulation.reset()
    yield
    simulation.reset()


def _node(**overrides):
    node = {
        "node_id": "sim-warm",
        "temperature": 24.0,
        "humidity": 88.0,
        "lux": 120.0,
        "x": 2.0,
        "y": 2.0,
        "wobble": 0.0,
    }
    node.update(overrides)
    return node


def test_disabled_by_default(fresh_db):
    state = simulation.state({})
    assert state["enabled"] is False
    assert state["nodes"] == []
    assert state["interval_seconds"] > 0


def test_node_id_is_forced_into_the_sim_namespace():
    assert validate_sim_node({"node_id": "warm", "temperature": 24, "humidity": 88})[
        "node_id"
    ] == "sim-warm"
    assert validate_sim_node(
        {"node_id": "sim-warm", "temperature": 24, "humidity": 88}
    )["node_id"] == "sim-warm"


def test_node_validation_rejects_impossible_values():
    with pytest.raises(ValidationError):
        validate_sim_node({"node_id": "x", "temperature": 24, "humidity": 140})
    with pytest.raises(ValidationError):
        validate_sim_node({"node_id": "x", "temperature": 24, "humidity": 88, "wobble": 9})
    with pytest.raises(ValidationError):
        validate_sim_node({"node_id": "", "temperature": 24, "humidity": 88})
    with pytest.raises(ValidationError):
        validate_sim_node({"node_id": "bad id!", "temperature": 24, "humidity": 88})


def test_tick_writes_through_the_real_pipeline(fresh_db):
    db.upsert_sim_node(_node())
    results = simulation.tick({})

    assert len(results) == 1
    result = results[0]
    assert result["node_id"] == "sim-warm"
    assert 0.0 <= result["fgpi"] <= 100.0
    assert result["risk_class"] in {"low", "moderate", "high", "critical"}
    assert len(result["species"]) == 5
    assert all("confidence" in entry for entry in result["species"])

    snapshot = db.latest_snapshot()
    assert snapshot["reading_id"] == result["reading_id"]
    assert snapshot["node_id"] == "sim-warm"
    assert snapshot["fgpi"] == result["fgpi"]

    last = simulation.state({})["last"]["sim-warm"]
    assert last["fgpi"] == result["fgpi"]
    assert last["species"]


def test_wobble_zero_holds_the_configured_values(fresh_db):
    db.upsert_sim_node(_node(temperature=24.0, humidity=88.0))
    result = simulation.tick({})[0]
    # Calibration is identity with the shipped config, so the stored values are
    # exactly what the operator typed.
    assert result["temperature"] == pytest.approx(24.0, abs=0.2)
    assert result["humidity"] == pytest.approx(88.0, abs=0.2)


def test_tick_skips_disabled_nodes(fresh_db):
    db.upsert_sim_node(_node(enabled=False))
    assert simulation.tick({}) == []
    assert db.latest_snapshot() is None


def test_enable_then_disable_writes_nothing_immediately(fresh_db):
    # The loop waits one full interval before its first round, so a quick
    # on/off never fabricates a sample.
    simulation.set_enabled(True, {})
    assert simulation.state({})["enabled"] is True
    simulation.set_enabled(False, {})
    assert simulation.state({})["enabled"] is False
    assert db.latest_snapshot() is None


def test_dashboard_includes_the_simulation_panel(app_client):
    page = app_client.get("/").get_data(as_text=True)
    assert 'id="simulation-panel"' in page
    assert 'id="sim-badge"' in page
    assert "Simulation" in page
    assert "not a measurement" in page.lower() or "synthetic" in page.lower()


def test_toggle_needs_a_token_or_the_dashboard_origin(app_client):
    anonymous = app_client.post("/api/simulation", json={"enabled": False})
    assert anonymous.status_code == 401

    allowed = app_client.post(
        "/api/simulation", json={"enabled": False}, headers=SAME_ORIGIN
    )
    assert allowed.status_code == 200


def test_node_crud_roundtrip(app_client):
    created = app_client.post(
        "/api/simulation/nodes",
        json={"node_id": "damp", "temperature": 20.0, "humidity": 93.0, "lux": 25.0},
        headers=AUTH,
    )
    assert created.status_code == 201
    body = created.get_json()
    assert body["node"]["node_id"] == "sim-damp"

    listed = app_client.get("/api/simulation").get_json()
    assert [node["node_id"] for node in listed["nodes"]] == ["sim-damp"]

    removed = app_client.delete("/api/simulation/nodes/sim-damp", headers=AUTH)
    assert removed.status_code == 200
    assert app_client.get("/api/simulation").get_json()["nodes"] == []


def test_node_form_posts_swap_the_panel(app_client):
    response = app_client.post(
        "/api/simulation/nodes",
        data={
            "node_id": "warm",
            "temperature": "26",
            "humidity": "85",
            "lux": "200",
            "wobble": "0",
        },
        headers={"HX-Request": "true", **SAME_ORIGIN},
    )
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'id="simulation-panel"' in html
    assert "sim-warm" in html

    app_client.delete("/api/simulation/nodes/sim-warm", headers=AUTH)


def test_table_partial_polls_without_the_form(app_client, fresh_db):
    """Regression: the 5 s poll used to wipe the form you were typing into."""
    db.upsert_sim_node(_node(node_id="sim-typing"))

    idle = app_client.get("/partials/simulation/table").get_data(as_text=True)
    assert 'id="sim-table"' in idle
    assert "sim-typing" in idle
    assert "<form" not in idle, "the poll must never replace the form"
    assert "every 5s" not in idle, "no polling while the simulator is off"

    # Long cadence so the background thread cannot fire during the test.
    simulation.set_enabled(True, {"simulation": {"interval_seconds": 300}})
    running = app_client.get("/partials/simulation/table").get_data(as_text=True)
    assert "every 5s" in running
    assert "<form" not in running


def test_panel_keeps_the_form_outside_the_poll(app_client, fresh_db):
    db.upsert_sim_node(_node())
    page = app_client.get("/partials/simulation").get_data(as_text=True)
    assert "<form" in page
    assert 'id="sim-table"' in page
    assert page.index("</form>") < page.index('id="sim-table"')


def test_training_skips_simulated_labels_by_default(fresh_db):
    spec = importlib.util.spec_from_file_location(
        "train_species", ROOT / "scripts" / "train_species.py"
    )
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)

    for node_id in ("sim-warm", "real-node"):
        reading_id = fresh_db.insert_reading(
            1_700_000_000, 1.0, 2.0, node_id, 24.0, 88.0, 100.0
        )
        fresh_db.insert_label(1_700_000_000, reading_id, "Aspergillus niger", True, 3)

    X, labels, classes, _order = trainer.load_from_db(temporal=False)
    assert len(labels) == 1 and classes == ["Aspergillus niger"]

    X_sim, labels_sim, _classes, _order = trainer.load_from_db(
        temporal=False, include_sim=True
    )
    assert len(labels_sim) == 2
    assert X_sim.shape[0] == 2
