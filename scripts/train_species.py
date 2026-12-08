#!/usr/bin/env python3
"""Offline species-suitability training (dev machine only, never on the Pi).

Feature order is fixed by the chosen feature set:

* ``--features raw``      -> [temperature_C, relative_humidity_percent, lux]
* ``--features temporal`` -> the 15 columns in ``app.models.features.FEATURE_NAMES``

Input modes
-----------
1. --data path.csv (preferred)
   CSV with columns species/T/RH/lux (common aliases accepted). Use real,
   published datasets only, e.g. the Figshare *Aspergillus* distribution
   extract (`training_data_species.csv`) or Data INRAE *Fusarium*
   ecophysiology records.

2. --from-db
   Labelled readings from the deployment database. This is the only source that
   can produce temporal features: each label is joined to the reading it was
   taken against and the reading's own past is reconstructed exactly as
   inference will do it.

3. no --data / no --from-db (bootstrap)
   Samples each species' documented cardinal niche from species_curves.json.
   This produces a usable model for pipeline testing, but it is a curve
   bootstrap, not an occurrence dataset. Say so when reporting results.

Evaluation
----------
``--chrono-split 0.8`` is the mandatory holdout: train on the earliest 80 % of
timestamps, test on the latest 20 %. Random splits leak the future into the
past and are only available behind the legacy ``--cv`` sanity check.

Guardrail: AI-generated datasets are rejected, including the known
`PsilocybeEnvironmentalSensitivity` example.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.models.species import CURVES_PATH, MODEL_DIR, RF_PATH  # noqa: E402

# East Java bounding box (lat, lon). Used by --region to keep only local rows.
EAST_JAVA_BBOX = (-8.8, -6.5, 111.0, 115.0)

FORBIDDEN_MARKERS = (
    "psilocybe",
    "environmentalsensitivity",
    "environmental_sensitivity",
    "ai-generated",
    "ai_generated",
)

MODEL_CHOICES = ("rf", "lightgbm", "xgboost")


def _guard(label: str, path: str = "") -> None:
    haystack = f"{path} {label}".lower()
    for marker in FORBIDDEN_MARKERS:
        if marker in haystack:
            raise SystemExit(
                f"Refusing dataset matching forbidden marker '{marker}'. "
                "Only published, non-AI-generated datasets may be used."
            )


def _pick(header: dict[str, str], *names: str) -> str | None:
    for name in names:
        if name in header:
            return header[name]
    return None


def _in_east_java(lat, lon) -> bool:
    if lat is None or lon is None:
        return False
    lat_min, lat_max, lon_min, lon_max = EAST_JAVA_BBOX
    return lat_min <= lat <= lat_max and lon_min <= lon <= lon_max


def load_csv(
    path: Path, region: str | None = None
) -> tuple[np.ndarray, list[str], list[str], list[int]]:
    _guard("", str(path))
    rows: list[list[float]] = []
    labels: list[str] = []
    order: list[int] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise SystemExit("CSV has no header row")
        header = {h.strip().lower(): h for h in reader.fieldnames}
        species_col = _pick(header, "species", "label", "name")
        temp_col = _pick(header, "temperature", "temp", "t")
        rh_col = _pick(header, "humidity", "rh", "relative_humidity")
        lux_col = _pick(header, "lux", "light")
        lat_col = _pick(header, "latitude", "lat", "decimallatitude")
        lon_col = _pick(header, "longitude", "lon", "lng", "decimalLongitude".lower())
        if not species_col or not temp_col or not rh_col:
            raise SystemExit("CSV must contain species, temperature and humidity columns")

        for row_index, row in enumerate(reader):
            label = (row.get(species_col) or "").strip()
            if not label:
                continue
            _guard(label)
            try:
                t = float(row[temp_col])
                rh = float(row[rh_col])
                lux = float(row[lux_col]) if lux_col and row.get(lux_col) else 0.0
            except (TypeError, ValueError):
                continue
            if not (-20.0 <= t <= 60.0) or not (0.0 <= rh <= 100.0):
                continue
            if region == "east_java":
                if not (lat_col and lon_col):
                    raise SystemExit(
                        "--region east_java needs latitude/longitude columns in the CSV"
                    )
                try:
                    lat = float(row[lat_col])
                    lon = float(row[lon_col])
                except (TypeError, ValueError):
                    # No coordinates: a label collected by this deployment is
                    # already in the region, so keep it. Only records that
                    # claim a location outside the bbox are dropped.
                    pass
                else:
                    if not _in_east_java(lat, lon):
                        continue
            rows.append([t, rh, max(0.0, lux)])
            labels.append(label)
            order.append(row_index)

    if not rows:
        raise SystemExit("No valid rows parsed from CSV")
    return (
        np.asarray(rows, dtype=float),
        labels,
        sorted(set(labels)),
        order,
    )


def load_synthetic(
    n_per_species: int, seed: int
) -> tuple[np.ndarray, list[str], list[str], list[int]]:
    with CURVES_PATH.open("r", encoding="utf-8") as fh:
        curves = json.load(fh)["species"]
    if not curves:
        raise SystemExit(f"No species curves in {CURVES_PATH}")

    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    labels: list[str] = []
    order: list[int] = []
    for curve in curves:
        t_min, t_opt, t_max = map(float, (curve["T_min"], curve["T_opt"], curve["T_max"]))
        rh_min, rh_opt = map(float, (curve["RH_min"], curve["RH_opt"]))
        lux = curve.get("lux_pref") or {}
        lux_min = float(lux.get("min", 0.0))
        lux_opt = float(lux.get("opt", 50.0))
        lux_max = float(lux.get("max", 1000.0))
        for _ in range(n_per_species):
            # Triangular draws put more samples near the documented optimum,
            # which makes the RF posterior track the parametric niche shape.
            t = rng.triangular(t_min, t_opt, t_max)
            rh = rng.triangular(rh_min, rh_opt, min(100.0, rh_opt + 3.0))
            if lux_max <= lux_opt:
                light = rng.uniform(0.0, 1000.0)
            else:
                light = rng.triangular(max(0.0, lux_min), lux_opt, lux_max)
            rows.append([t, rh, light])
            labels.append(str(curve["name"]))
            order.append(len(order))
    return np.asarray(rows, dtype=float), labels, sorted(set(labels)), order


def load_from_db(
    temporal: bool = False, include_sim: bool = False
) -> tuple[np.ndarray, list[str], list[str], list[int]]:
    """Labelled readings from the deployment database, oldest first.

    This is the only source that can produce temporal features: each label is
    joined to the reading it was taken against, and the reading's own history
    is reconstructed exactly as inference will do it, so there is no leakage
    from future rows. The returned `order` is the reading timestamp, which is
    what the chronological split sorts on.

    Rows from dashboard simulation nodes (`sim-*`) are skipped unless
    `include_sim` is set: a demo session must not silently become training
    data, or the model learns the simulator's settings rather than the room.
    """
    from app import db
    from app.models import features as feature_engine

    rows = db.labels_with_readings(0)
    rows.sort(key=lambda row: (int(row.get("reading_ts") or row.get("ts") or 0), row["id"]))
    columns: list[list[float]] = []
    labels: list[str] = []
    order: list[int] = []
    skipped_sim = 0
    for row in rows:
        if not row.get("observed"):
            continue
        if not include_sim and str(row.get("node_id") or "").startswith("sim-"):
            skipped_sim += 1
            continue
        reading_id = row.get("reading_id")
        if reading_id is None:
            continue
        label = str(row.get("species") or "").strip()
        if not label:
            continue
        if temporal:
            try:
                vector = feature_engine.to_vector(
                    feature_engine.build_features(int(reading_id), use_cache=False)
                )
            except (ValueError, TypeError):
                continue
            columns.append(vector)
        else:
            temperature, humidity = row.get("temperature"), row.get("humidity")
            if temperature is None or humidity is None:
                continue
            lux = row.get("lux")
            columns.append(
                [
                    float(temperature),
                    float(humidity),
                    float(lux) if lux is not None and lux >= 0 else 0.0,
                ]
            )
        labels.append(label)
        order.append(int(row.get("reading_ts") or row.get("ts") or 0))

    if not columns:
        raise SystemExit(
            "No labelled readings in the database. Label samples on the dashboard "
            "(or POST /api/labels) before training on temporal features."
        )
    if skipped_sim:
        print(
            f"Skipped {skipped_sim} label(s) from sim-* dashboard nodes "
            "(pass --include-sim to keep them)"
        )
    return np.asarray(columns, dtype=float), labels, sorted(set(labels)), order


def feature_names(temporal: bool) -> list[str]:
    if temporal:
        from app.models import features as feature_engine

        return list(feature_engine.FEATURE_NAMES)
    return ["temperature_C", "relative_humidity_percent", "lux"]


def make_model(name: str, args) -> tuple[object, str]:
    """Build the estimator; fall back to RF when an optional lib is absent.

    RF stays the guaranteed path, so the project never hard-depends on
    LightGBM or XGBoost being installed on the dev machine.
    """
    from sklearn.ensemble import RandomForestClassifier

    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError:
            print("lightgbm not installed; falling back to RandomForest "
                  "(pip install lightgbm to use it)")
            name = "rf"
        else:
            return (
                LGBMClassifier(
                    n_estimators=max(50, args.trees),
                    num_leaves=31,
                    min_child_samples=5,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=args.seed,
                    n_jobs=-1,
                    verbose=-1,
                ),
                "lightgbm",
            )
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError:
            print("xgboost not installed; falling back to RandomForest "
                  "(pip install xgboost to use it)")
            name = "rf"
        else:
            return (
                XGBClassifier(
                    n_estimators=max(50, args.trees),
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=args.seed,
                    n_jobs=-1,
                    tree_method="hist",
                    eval_metric="mlogloss",
                ),
                "xgboost",
            )
    return (
        RandomForestClassifier(
            n_estimators=max(50, args.trees),
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=args.seed,
        ),
        "rf",
    )


def class_weights(labels: list[str], classes: list[str]) -> np.ndarray:
    """Inverse-frequency sample weights, so rare species are not ignored."""
    counts = {name: labels.count(name) for name in classes}
    total = float(len(labels))
    k = max(1, len(classes))
    return np.asarray(
        [total / (k * max(1, counts.get(label, 1))) for label in labels], dtype=float
    )


def chrono_split(
    labels: list[str], order: list[int], ratio: float
) -> tuple[list[int], list[int]]:
    """Earliest `ratio` of the timestamps for training, the rest for testing."""
    n = len(labels)
    ranked = sorted(range(n), key=lambda index: (order[index], index))
    cut = int(round(n * max(0.1, min(0.95, ratio))))
    cut = max(1, min(n - 1, cut))
    return ranked[:cut], ranked[cut:]


def _encode(labels: list[str], classes: list[str]) -> list[int]:
    index_of = {name: index for index, name in enumerate(classes)}
    return [index_of[label] for label in labels]


def _fit(
    name: str,
    X: np.ndarray,
    y: list[str],
    classes: list[str],
    weights: np.ndarray,
    args,
) -> tuple[object, str]:
    model, name = make_model(name, args)
    if name == "xgboost":
        model.fit(X, _encode(y, classes), sample_weight=weights)
    else:
        model.fit(X, y, sample_weight=weights)
    return model, name


def _probabilities(model, name: str, X: np.ndarray, classes: list[str]) -> np.ndarray:
    proba = np.asarray(model.predict_proba(X), dtype=float)
    if name == "xgboost":
        return proba  # columns follow the encoded 0..k-1 class order
    columns = [str(value) for value in getattr(model, "classes_", [])]
    if len(columns) == len(classes) and set(columns) == set(classes):
        index = [columns.index(name_) for name_ in classes]
        return proba[:, index]
    return proba


def expected_calibration_error(
    proba: np.ndarray, truth: list[str], classes: list[str], bins: int = 10
) -> float:
    """|accuracy - confidence| averaged over equal-width confidence bins."""
    if len(truth) == 0:
        return 0.0
    totals = [0.0] * bins
    corrects = [0.0] * bins
    for row, label in zip(proba, truth):
        confidence = float(np.max(row))
        predicted = classes[int(np.argmax(row))]
        bucket = min(bins - 1, max(0, int(confidence * bins)))
        totals[bucket] += 1.0
        corrects[bucket] += 1.0 if predicted == label else 0.0
    ece = 0.0
    for bucket in range(bins):
        if totals[bucket] <= 0:
            continue
        ece += (totals[bucket] / len(truth)) * abs(
            corrects[bucket] / totals[bucket] - (bucket + 0.5) / bins
        )
    return ece


def per_class_report(
    truth: list[str], predicted: list[str], classes: list[str]
) -> dict[str, dict[str, float]]:
    report: dict[str, dict[str, float]] = {}
    for name in classes:
        tp = sum(1 for p, t in zip(predicted, truth) if p == name and t == name)
        fp = sum(1 for p, t in zip(predicted, truth) if p == name and t != name)
        fn = sum(1 for p, t in zip(predicted, truth) if p != name and t == name)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int(sum(1 for t in truth if t == name)),
        }
    return report


def macro_f1(truth: list[str], predicted: list[str], classes: list[str]) -> float:
    scores = [
        entry["f1"] for entry in per_class_report(truth, predicted, classes).values()
    ]
    return round(sum(scores) / len(scores), 4) if scores else 0.0


def evaluate_holdout(
    name: str,
    X: np.ndarray,
    labels: list[str],
    classes: list[str],
    order: list[int],
    args,
    *,
    lds: bool = False,
) -> dict:
    """Fit on the earliest rows, score on the latest, report honest metrics."""
    train_idx, test_idx = chrono_split(labels, order, args.chrono_split)
    weights = class_weights(labels, classes)
    model, fitted_name = _fit(
        name,
        X[train_idx],
        [labels[index] for index in train_idx],
        classes,
        weights[train_idx],
        args,
    )
    proba = _probabilities(model, fitted_name, X[test_idx], classes)
    if lds:
        # Logit adjustment: divide by the class prior before renormalising, so
        # a rare species is not drowned by the majority class.
        priors = np.asarray(
            [max(1e-6, labels.count(c) / max(1, len(labels))) for c in classes]
        )
        proba = proba / priors
        proba = proba / np.maximum(proba.sum(axis=1, keepdims=True), 1e-12)
    truth = [labels[index] for index in test_idx]
    predicted = [classes[int(np.argmax(row))] for row in proba]
    result = {
        "model": fitted_name,
        "rows": len(test_idx),
        "train_rows": len(train_idx),
        "macro_f1": macro_f1(truth, predicted, classes),
        "ece": round(expected_calibration_error(proba, truth, classes), 4),
        "per_class": per_class_report(truth, predicted, classes),
    }
    from app.models.species import fit_temperature

    result["calibration"] = fit_temperature(proba.tolist(), truth, classes)
    return result


def _cv_report(model, X, labels, folds: int, seed: int) -> dict:
    """Legacy shuffled CV, kept as a sanity check only (it leaks the future)."""
    from sklearn.metrics import classification_report, f1_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    predicted = cross_val_predict(model, X, labels, cv=splitter, n_jobs=-1)
    report = classification_report(
        labels, predicted, output_dict=True, zero_division=0
    )
    macro = float(f1_score(labels, predicted, average="macro", zero_division=0))
    print("")
    print(f"{folds}-fold shuffled CV (macro-F1 {macro:.3f}) - sanity check only")
    for name, metrics in sorted(report.items()):
        if not isinstance(metrics, dict):
            continue
        print(
            f"  {name:<34} precision {metrics.get('precision', 0):.3f}"
            f"  recall {metrics.get('recall', 0):.3f}"
            f"  f1 {metrics.get('f1-score', 0):.3f}"
            f"  n={int(metrics.get('support', 0))}"
        )
    return {
        "macro_f1": round(macro, 4),
        "per_class": {
            k: v for k, v in report.items() if isinstance(v, dict) and k not in {"accuracy"}
        },
        "folds": folds,
        "split": "shuffled",
    }


def _print_holdout(label: str, result: dict) -> None:
    print(
        f"  {label:<9} macro-F1 {result['macro_f1']:.3f}"
        f"  ECE {result['ece']:.3f}"
        f"  T_cal {result['calibration']['temperature']:.2f}"
        f"  n={result['rows']} (train {result['train_rows']})"
    )


def _ablation(args) -> dict:
    """Baseline [T,RH,L] vs the full temporal vector, same chronological split."""
    report: dict[str, dict] = {}
    for name, temporal in (("baseline", False), ("upgraded", True)):
        try:
            X, labels, classes, order = load_from_db(
                temporal=temporal, include_sim=getattr(args, "include_sim", False)
            )
        except SystemExit as exc:
            report[name] = {"skipped": str(exc)}
            continue
        try:
            report[name] = evaluate_holdout(args.model, X, labels, classes, order, args)
        except ValueError as exc:
            report[name] = {"skipped": str(exc)}

    print("")
    print(f"Chronological ablation (train earliest {args.chrono_split:.0%}, test latest)")
    for name in ("baseline", "upgraded"):
        entry = report.get(name, {})
        if "macro_f1" in entry:
            _print_holdout(name, entry)
        else:
            print(f"  {name:<9} skipped: {entry.get('skipped')}")

    baseline = report.get("baseline", {}).get("macro_f1")
    upgraded = report.get("upgraded", {}).get("macro_f1")
    if isinstance(baseline, float) and isinstance(upgraded, float):
        delta = upgraded - baseline
        report["delta_macro_f1"] = round(delta, 4)
        verdict = "SHIP" if delta > 0 else "DO NOT SHIP"
        print(f"  delta     {delta:+.3f}  -> {verdict}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=None, help="real training CSV")
    parser.add_argument(
        "--out", type=Path, default=None, help="output joblib path (model/region aware default)"
    )
    parser.add_argument("--n", type=int, default=400, help="samples per species in bootstrap mode")
    parser.add_argument("--trees", type=int, default=250)
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="lightgbm",
        help="lightgbm (default), xgboost, or rf; optional libs fall back to rf",
    )
    parser.add_argument(
        "--from-db",
        action="store_true",
        help="train from labelled readings in FUNGI_DB (required for temporal features)",
    )
    parser.add_argument(
        "--features",
        choices=["raw", "temporal"],
        default="raw",
        help="raw = [T, RH, lux]; temporal = the 15-column history vector",
    )
    parser.add_argument(
        "--chrono-split",
        type=float,
        default=0.8,
        help="fraction of the earliest timestamps used for training (0.8 = 80/20)",
    )
    parser.add_argument(
        "--lds",
        action="store_true",
        help="apply prior-corrected logit adjustment at evaluation time",
    )
    parser.add_argument(
        "--include-sim",
        action="store_true",
        help="keep labels taken on sim-* dashboard simulation nodes (skipped by default)",
    )
    parser.add_argument(
        "--ablate",
        action="store_true",
        help="compare baseline vs upgraded features on the chronological split",
    )
    parser.add_argument(
        "--region",
        default=None,
        choices=["default", "east_java"],
        help="east_java filters CSV rows to the East Java bbox and names the meta file",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=0,
        help="legacy shuffled k-fold sanity check (0 = off; never use for the ship decision)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        from joblib import dump
        from sklearn.model_selection import StratifiedKFold
    except ImportError:
        raise SystemExit("Install scikit-learn and joblib on the dev machine first")

    if args.features == "temporal" and not args.from_db:
        raise SystemExit(
            "--features temporal needs --from-db: the history columns come from each "
            "reading's past rows, which a CSV line does not carry."
        )
    if args.ablate and not args.from_db:
        raise SystemExit(
            "--ablate needs --from-db: both feature sets must come from the same labels"
        )

    if args.from_db:
        X, labels, classes, order = load_from_db(
            temporal=args.features == "temporal", include_sim=args.include_sim
        )
        provenance = f"labels from FUNGI_DB ({args.features} features)"
    elif args.data:
        X, labels, classes, order = load_csv(args.data, region=args.region)
        provenance = f"CSV {args.data}"
    else:
        X, labels, classes, order = load_synthetic(max(50, args.n), args.seed)
        provenance = f"bootstrap from {CURVES_PATH.name} (not an occurrence dataset)"

    if len(classes) < 2:
        raise SystemExit("Need at least two species/classes to train a classifier")
    print(f"Loaded {len(labels)} samples, {len(classes)} classes ({provenance})")

    ablation = _ablation(args) if args.ablate else None

    # Final artifact: trained on everything available, evaluated above.
    weights = class_weights(labels, classes)
    model, fitted_name = _fit(args.model, X, labels, classes, weights, args)

    out = args.out
    if out is None:
        suffix = "_east_java" if args.region == "east_java" else ""
        out = RF_PATH if fitted_name == "rf" and not suffix else (
            MODEL_DIR / "trained" / f"species_{fitted_name}{suffix}.joblib"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    dump(model, out)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")

    names = feature_names(args.features == "temporal")
    ranges = {
        name: [round(float(np.min(X[:, index])), 2), round(float(np.max(X[:, index])), 2)]
        for index, name in enumerate(names)
    }
    # Confidence scoring looks up these two names regardless of the vector.
    ranges.setdefault("temperature", ranges[names[0]])
    ranges.setdefault("humidity", ranges[names[1]])

    cv_summary = None
    if args.cv and args.cv >= 2:
        folds = min(int(args.cv), min(labels.count(c) for c in classes))
        if folds >= 2:
            cv_summary = _cv_report(model, X, labels, folds, args.seed)

    meta = {
        "trained_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "region": args.region or "default",
        "provenance": provenance,
        "rows": int(X.shape[0]),
        "classes": classes,
        "class_counts": {c: int(labels.count(c)) for c in classes},
        "model": fitted_name,
        "requested_model": args.model,
        "class_weights": "inverse_frequency" + (" + lds" if args.lds else ""),
        "features": args.features,
        "feature_order": names,
        "feature_ranges": ranges,
        "chrono_split": round(float(args.chrono_split), 4),
        "holdout": ablation.get("upgraded") if ablation else None,
        "ablation": ablation,
        "calibration": {
            "method": "none (run scripts/calibrate_model.py)",
            "temperature": 1.0,
        },
        "trees": int(args.trees),
        "cv": cv_summary,
        "warning": "predicted niche suitability, not detection",
    }
    meta_path = out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + chr(10), encoding="utf-8")
    print(f"Wrote {meta_path}")
    print(f"Feature order: {names}")
    print("Reminder: predict_proba ranks niche suitability; it is not detection.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
