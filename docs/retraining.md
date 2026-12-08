# Retraining workflow

Everything here runs on a dev machine, never on the Pi at runtime. The Pi only
loads the resulting `.joblib` and optionally updates the small SGD adapter in
place (see [On-device adaptation](#on-device-adaptation)).

```
labels CSV ──┐
             ├─ merge_training_data.py ─→ combined.csv ─→ train_species.py
regional CSV ┘                                                   │
                                                                 ├─→ *.joblib
                                                    compress_model.py
                                                                 └─→ *.meta.json
```

## 0. Collect labels on the dashboard

Each species row has a **record sighting** control: `✓ present` / `✗ absent`,
a 1–5 confidence slider and an optional note. That writes to the `labels`
table (manual entry only; the Pi has no camera and never infers a label).

Export them:

```bash
TOKEN=$(grep -A2 'ingest_token' config.yaml | head -1)   # or set MUSHY_INGEST_TOKEN
curl -H "Authorization: Bearer $TOKEN" \
     "http://pi:5000/api/labels/export.csv?since=2025-01-01" -o labels.csv
```

The export joins each label to the reading that was current when it was
recorded, so it carries `temperature`, `humidity`, `lux`, `x`, `y`, `node_id`.

## 1. Get a regional prior

```bash
# Filter a published occurrence extract to the East Java bbox
python scripts/fetch_regional_data.py \
  --filter ~/downloads/training_data_species.csv \
  --out data/regional/aspergillus_indonesia.csv

# Presence check for the local genera (no T/RH; not a training set)
python scripts/fetch_regional_data.py --gbif
```

`--gbif` answers "is this species actually recorded in East Java?". It cannot
answer "at what temperature does it grow" — occurrences carry no T/RH. Use it
to sanity-check the regional overlay, not to fit a model.

## 2. Merge labels with the prior

```bash
python scripts/merge_training_data.py \
  --base data/regional/aspergillus_indonesia.csv \
  --labels labels.csv \
  --out data/regional/combined.csv \
  --label-weight 5
```

Rules that keep labels honest:

- a `present` label becomes a training row for that species;
- an `absent` label becomes a negative **only if another species was marked
  present at the same reading** — otherwise "nobody looked" would be recorded
  as "not there" (censoring bias);
- labels are weighted above the prior (`--label-weight`) and rows are
  rebalanced by inverse class frequency, so a rare species is not drowned out.

## 3. Train and evaluate on a chronological holdout

```bash
python scripts/train_species.py \
  --data data/regional/combined.csv \
  --region east_java \
  --model lightgbm \
  --chrono-split 0.8 \
  --trees 250 \
  --out app/models/trained/species_rf_east_java.joblib
```

Trains on the earliest 80 % of rows and reports per-class precision/recall,
macro-F1 and ECE on the latest 20 %. `--model lightgbm` is the default and
falls back to `rf` when the library is absent; `--cv 5` remains available as a
shuffled sanity check but leaks the future, so it is not the ship decision.
Writes `species_rf_east_java.meta.json` next to the model with: timestamp, row
count, class distribution, feature order/ranges, the holdout report and the
ablation block. The feature ranges are what `confidence: high` means at
runtime — an input inside them has evidence behind it, an input outside them
does not.

## 4. Compress for the Pi

```bash
python scripts/compress_model.py \
  --in  app/models/trained/species_rf_east_java.joblib \
  --data data/regional/combined.csv \
  --out app/models/trained/species_rf_east_java.min.joblib \
  --max-depth 12 --max-leaves 4096
```

Refits a shallower forest and **rejects the result** when macro-F1 drops more
than 2 points (exit code 2). Without `--data` it only recompresses losslessly
and makes no accuracy claim — the script says which mode it used.

## 5. Deploy and reload

```bash
scp app/models/trained/species_rf_east_java*.{joblib,json} \
    pi:~/fungi-forecast/app/models/trained/
ssh pi 'sudo systemctl restart fungi-server'
# then point the config at the compressed file:
#   species.model_path: app/models/trained/species_rf_east_java.min.joblib
```

The loader hot-reloads when the joblib mtime changes, so a restart is only
needed to be certain.

## On-device adaptation

`fungi-incremental.timer` runs `scripts/nightly_sgd_update.py` nightly at
02:00. It calls `SGDClassifier.partial_fit` on labels that arrived since the
last run and blends the result with the RF posterior
(`species.blend_sgd_weight`, default 0.3).

It skips unless **all** of these hold:

| Guard | Default | Config |
|---|---|---|
| New labels since last run | ≥ 20 | `species.min_new_labels` |
| Free RAM | ≥ 300 MB | `species.sgd.min_free_mb` |
| SoC temperature | < 70 °C | `species.sgd.max_soc_temp_c` |
| At least two species in the batch | — | — |

Every run appends one line to `logs/incremental.log` with the label count,
RSS and duration. A run costs roughly 4 W for a few seconds; 02:00 keeps it
clear of the daily thermal peak.

## Temporal features (trajectory, not snapshot)

Fungal growth follows the *history* of the environment — IEA Annex 14 ties risk
to the duration of exposure above a humidity threshold. `app/models/features.py`
builds that context from the reading's own past rows. `build_features()` returns
**exactly** these 15 keys, and `FEATURE_NAMES` is the model vector in order:

| Group | Columns | Units |
|---|---|---|
| raw | `T`, `RH`, `L` | °C, %RH, lux |
| derivatives | `dT_dt`, `dRH_dt`, `dL_dt` | per **second** |
| trend | `RH_slope_60` (least squares, 60 min) | per **second** |
| time-of-wetness | `frac_above_80_24h`, `frac_above_80_7d` | 0–1 |
| history means | `T_mean_24h`, `RH_mean_24h`, `T_mean_7d`, `RH_mean_7d` | °C / %RH |
| condensation | `dew_point`, `T_minus_dew_point` | °C |

Per-second deltas are deliberate: FGPI momentum multiplies `RH_slope_60` by
3600 to get %RH per hour, and the wetness fractions are dimensionless, so a
sampling-cadence change does not silently rescale the vector.

Means and fractions are time-weighted over the **observed** span, with each
interval capped at `features.max_gap_seconds`, so downtime never counts as
exposure. Wetness uses the trapezoid midpoint, so one spike between two dry
samples contributes half an interval rather than a full one.

Cost: one indexed query for the ≤120-row buffer (`idx_readings_node_ts`) plus an
incrementally maintained per-node exposure cache. Steady state is ~7 ms per
reading on a dev box; the first call after a restart scans the 7-day window
(~180 ms cold on the fixture DB) and pruning `fungi.db` resets it.

### Training on temporal features

Temporal features need a history, so they can only come from labelled readings
in the deployment database — not from a CSV row:

```bash
# chronological ablation: baseline [T,RH,L] vs the 15-column vector
python scripts/train_species.py --from-db --features temporal --ablate \
    --model lightgbm --chrono-split 0.8 \
    --out app/models/trained/species_temporal.joblib

# calibrate the reported probabilities (temperature scaling)
python scripts/calibrate_model.py --model-path \
    app/models/trained/species_temporal.joblib --from-db --features temporal
```

`--chrono-split 0.8` trains on the earliest 80 % of timestamps and tests on the
latest 20 %. A shuffled split leaks the future into the past and is available
only behind `--cv` as a sanity check; never use it for the ship decision.

`--ablate` prints, for the same split and the same labels:

```
  baseline  macro-F1 0.222  ECE 0.265  T_cal 2.40  n=40 (train 160)
  upgraded  macro-F1 0.333  ECE 0.083  T_cal 0.25  n=40 (train 160)
  delta     +0.111  -> SHIP
```

**Do not deploy a temporal model that does not beat the baseline macro-F1 on
your own labels.** The numbers are also stored under `meta["ablation"]`.

`--model` selects `lightgbm` (default), `xgboost` or `rf`. Both boosted
backends are optional: if the library is missing the script prints a warning
and trains a RandomForest instead, so RF remains the guaranteed path. Rare
species get inverse-frequency sample weights; `--lds` additionally applies
prior-corrected logit adjustment at evaluation time.

Both models carry `feature_order`, per-column `feature_ranges` and the
`temperature`/`humidity` aliases in `meta.json`. The ranges are what
`confidence: high` means at runtime.

Labels taken on dashboard simulation nodes (`node_id` starting with `sim-`) are
skipped by `--from-db` so a demo session cannot become training data. Pass
`--include-sim` only when you deliberately want the simulator's settings in the
model; the script prints how many rows it skipped either way.

### Probability calibration

A tree ensemble's `predict_proba` is an average of leaf frequencies, not a
frequency of correct answers. `scripts/calibrate_model.py` re-fits a clone on
the earliest 80 %, fits one scalar `T_cal` on the latest 20 %, and writes it to
`meta["calibration"]` with NLL/ECE before and after:

```
T_cal:  0.250
NLL:    0.0609 -> 0.0001
ECE:    0.0800 -> 0.0500
```

At inference `species.temperature_scale()` applies `softmax(log p / T_cal)`, so
a reported 0.7 means roughly seven times in ten. `T_cal > 1` means the model was
over-confident; `< 1` means it was under-confident.

### Switching inference over

Nothing needs a flag: `predict_species(reading_id)` builds the history and
scores the 15 columns when the installed joblib was fitted on them
(`n_features_in_ > 3`), and the 3 raw columns otherwise. The frozen
`predict_species(T, RH, L)` form still works; a temporal model without a
`history=` argument falls back to the parametric tier rather than scoring a
zero vector. The SGD adapter mirrors the RF's width; if you swap between raw and
temporal models, delete `app/models/trained/species_sgd.joblib` so it is
rebuilt at the right width.

Loaded models are forced to `n_jobs = 1`: inference scores one row per call, so
a parallel forest only pays joblib's thread-pool startup (measured 27.5 ms →
5.5 ms per `predict_proba`). Training still uses every core.

`fgpi.momentum_k` is the FGPI-side equivalent for the parametric tier:
`FGPI × (1 + clamp(k · RH_slope_60 · 3600, −0.10, +0.10))`, with `k = 0.02` by
default (a 5 %RH/h trend moves the score 3.6 %). The modifier can never move the
index more than 10 %, and `momentum_k: 0.0` restores the literal spec §8 number.

## Runtime inference order

1. **SGD adapter**, if it exists, is younger than 72 h and blending is enabled:
   `score = 0.7 × RF + 0.3 × SGD`.
2. **Regional RF**, if `species_rf_east_java.joblib` exists (or `model_path`).
3. **Parametric overlay**, always available; this is the fallback on a fresh
   install.

`backend_name()` in the dashboard header names whichever path answered.

## What "confidence" means

| Level | Condition |
|---|---|
| `high` | a trained model answered and the input is inside its training range |
| `medium` | parametric curves, input comfortably inside the niche envelope |
| `low` | near/outside the envelope, or a model extrapolating |

Confidence describes the **evidence**, not the score. A `low` 90 % is still
just a hypothesis.
