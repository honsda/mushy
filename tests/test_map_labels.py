"""Map site labels must never name a species the data does not support."""

from __future__ import annotations

from app.server import site_label


def _row(**over):
    row = {
        "node_id": "pi-01",
        "fgpi": 36.4,
        "risk_class": "moderate",
        "species": "Aspergillus flavus",
        "suitability": 0.0,
    }
    row.update(over)
    return row


def test_zero_suitability_labels_none():
    assert site_label(_row()).endswith("\nnone")


def test_positive_suitability_names_the_species():
    label = site_label(_row(suitability=0.41))
    assert label.splitlines() == ["pi-01", "FGPI 36 moderate", "A. flavus"]


def test_missing_prediction_row_labels_none():
    assert site_label(_row(species=None, suitability=None)).endswith("\nnone")


def test_unparseable_suitability_labels_none():
    assert site_label(_row(suitability="oops")).endswith("\nnone")