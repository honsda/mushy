#!/usr/bin/env python3
"""Temperature scaling for a trained species model (offline, dev machine).

A tree ensemble's `predict_proba` is an average of leaf frequencies, not a
frequency of correct answers: a 0.9 often means 0.7 in practice. Reporting
"predicted suitability 0.90" when the model is right 70 % of the time is a
false claim about the evidence.

This script fits one scalar `T_cal` on a **chronological** holdout:

    p_cal = softmax(log(p) / T_cal)

and writes it into the model's `meta.json`. `app/models/species.py` applies it
at inference, so the reported percentage is calibrated rather than a rank.

Method note
-----------
The deployed joblib is trained on every labelled row, so calibrating against
its own training tail would leak. This script therefore re-fits a clone on the
earliest `--chrono-split` fraction, fits `T_cal` on the latest fraction, and
stores that temperature for the full-data model. Same split, no leakage.

Usage
-----
    python scripts/calibrate_model.py --from-db --features temporal
    python scripts/calibrate_model.py --model-path app/models/trained/species_rf.joblib \\
        --from-db --features raw
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import numpy as np  # noqa: E402

import train_species as trainer  # noqa: E402
from app.models import species  # noqa: E402


def _nll(proba: np.ndarray, truth: list[str], classes: list[str], temperature: float) -> float:
    import math

    index_of = {name: index for index, name in enumerate(classes)}
    total = 0.0
    rows = 0
    for row, label in zip(proba, truth):
        index = index_of.get(str(label))
        if index is None:
            continue
        scaled = species.temperature_scale([float(p) for p in row], temperature)
        total -= math.log(max(scaled[index], 1e-12))
        rows += 1
    return total / rows if rows else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="joblib to annotate (default: the model the deployment would load)",
    )
    parser.add_argument("--data", type=Path, default=None, help="training CSV")
    parser.add_argument("--from-db", action="store_true", help="labels from FUNGI_DB (default)")
    parser.add_argument(
        "--features",
        choices=["raw", "temporal"],
        default=None,
        help="default: whatever the model's meta.json says",
    )
    parser.add_argument("--chrono-split", type=float, default=0.8)
    parser.add_argument("--region", default=None, choices=["default", "east_java"])
    parser.add_argument("--trees", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    path = args.model_path or species._model_path()
    if not path.exists():
        raise SystemExit(f"No model at {path}; train one first (scripts/train_species.py)")
    meta_path = path.with_suffix(".meta.json")
    meta: dict = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}

    features = args.features or str(meta.get("features") or "raw")
    if features == "temporal" and not (args.from_db or args.data):
        raise SystemExit("--features temporal needs --from-db (a CSV row has no history)")

    if args.data:
        X, labels, classes, order = trainer.load_csv(args.data, region=args.region)
    else:
        X, labels, classes, order = trainer.load_from_db(temporal=features == "temporal")

    train_idx, test_idx = trainer.chrono_split(labels, order, args.chrono_split)
    weights = trainer.class_weights(labels, classes)
    model_name = str(meta.get("model") or "rf")

    class _Args:
        pass

    fit_args = _Args()
    fit_args.trees = args.trees
    fit_args.seed = args.seed

    model, fitted_name = trainer._fit(
        model_name,
        X[train_idx],
        [labels[index] for index in train_idx],
        classes,
        weights[train_idx],
        fit_args,
    )
    proba = trainer._probabilities(model, fitted_name, X[test_idx], classes)
    truth = [labels[index] for index in test_idx]

    best = species.fit_temperature(proba.tolist(), truth, classes)
    temperature = float(best["temperature"])
    nll_before = _nll(proba, truth, classes, 1.0)
    nll_after = _nll(proba, truth, classes, temperature)
    ece_before = trainer.expected_calibration_error(proba, truth, classes)
    scaled = np.asarray(
        [species.temperature_scale([float(p) for p in row], temperature) for row in proba]
    )
    ece_after = trainer.expected_calibration_error(scaled, truth, classes)

    print(f"Model:        {path}")
    print(f"Feature set:  {features}")
    print(f"Holdout:      {len(test_idx)} rows (trained clone on {len(train_idx)})")
    print(f"T_cal:        {temperature:.3f}")
    print(f"NLL:          {nll_before:.4f} -> {nll_after:.4f}")
    print(f"ECE:          {ece_before:.4f} -> {ece_after:.4f}")

    meta["calibration"] = {
        "method": "temperature_scaling",
        "temperature": round(temperature, 4),
        "nll_before": round(float(nll_before), 6),
        "nll_after": round(float(nll_after), 6),
        "ece_before": round(float(ece_before), 6),
        "ece_after": round(float(ece_after), 6),
        "holdout_rows": int(len(test_idx)),
        "chrono_split": round(float(args.chrono_split), 4),
        "features": features,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {meta_path}")
    if temperature > 1.0:
        print("T_cal > 1: the model was over-confident; probabilities are now softer.")
    elif temperature < 1.0:
        print("T_cal < 1: the model was under-confident; probabilities are now sharper.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
