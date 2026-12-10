"""Train the candidates on the oldest months, pick the best on the validation months, calibrate it there, and judge
the result on the newest months that no step has seen (out-of-time test)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from . import metrics
from .data import CATEGORICAL, NUMERIC, TARGET, time_split
from .models import candidates, torch_available

FEATURES = NUMERIC + CATEGORICAL


@dataclass
class TrainingResult:
    chosen: str
    model: object
    comparison: pd.DataFrame
    test: dict
    calibration: pd.DataFrame
    stability: dict
    reference: dict = field(default_factory=dict)


def train(frame: pd.DataFrame, seed: int = 0, include_torch: bool | None = None) -> TrainingResult:
    include_torch = torch_available() if include_torch is None else include_torch
    train_set, valid_set, test_set = time_split(frame)
    rows, fitted = [], {}
    for name, pipeline in candidates(seed, include_torch).items():
        pipeline.fit(train_set[FEATURES], train_set[TARGET])
        fitted[name] = pipeline
        for split, part in (("validation", valid_set), ("out_of_time", test_set)):
            rows.append({"model": name, "split": split, **metrics.summary(part[TARGET], pipeline.predict_proba(part[FEATURES])[:, 1])})
    comparison = pd.DataFrame(rows)

    # The choice uses the validation months only; the out-of-time rows are reported, never used to choose.
    validation = comparison[comparison["split"] == "validation"].set_index("model")
    chosen = str(validation["auc"].idxmax())
    calibrated = CalibratedClassifierCV(FrozenEstimator(fitted[chosen]), method="sigmoid")
    calibrated.fit(valid_set[FEATURES], valid_set[TARGET])

    test_pd = calibrated.predict_proba(test_set[FEATURES])[:, 1]
    train_pd = calibrated.predict_proba(train_set[FEATURES])[:, 1]
    stability = {"score_psi": round(metrics.psi(metrics.score_from_pd(train_pd), metrics.score_from_pd(test_pd)), 4)}
    for column in NUMERIC:
        stability[column] = round(metrics.psi(train_set[column], test_set[column]), 4)

    reference = {column: float(train_set[column].median()) for column in NUMERIC}
    reference.update({column: str(train_set[column].mode()[0]) for column in CATEGORICAL})
    return TrainingResult(chosen, calibrated, comparison, metrics.summary(test_set[TARGET], test_pd),
                          metrics.calibration_table(test_set[TARGET], test_pd), stability, reference)


def save(result: TrainingResult, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    version = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    bundle = {"model": result.model, "chosen": result.chosen, "version": version, "features": FEATURES,
              "reference": result.reference, "test": result.test}
    path = folder / "model.joblib"
    joblib.dump(bundle, path)
    (folder / "metrics.json").write_text(json.dumps(
        {"version": version, "chosen": result.chosen, "out_of_time_test": result.test, "stability": result.stability,
         "comparison": result.comparison.to_dict("records")}, indent=2), encoding="utf-8")
    (folder / "report.md").write_text(report(result, version), encoding="utf-8")
    return path


def report(result: TrainingResult, version: str) -> str:
    def table(frame: pd.DataFrame) -> str:
        head = "| " + " | ".join(frame.columns) + " |\n|" + "---|" * len(frame.columns) + "\n"
        return head + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False))

    drift = "\n".join(f"| {k} | {v} | {'stable' if v < 0.1 else 'watch' if v < 0.25 else 'shifted'} |"
                      for k, v in result.stability.items())
    return f"""# Model report {version}

Chosen on the validation months: **{result.chosen}**, then calibrated (Platt scaling) on the same months.

## Out-of-time test (newest months, never used for training, choosing or calibrating)

AUC {result.test['auc']} · Gini {result.test['gini']} · KS {result.test['ks']} · Brier {result.test['brier']} ·
mean predicted PD {result.test['mean_pd']} vs observed default rate {result.test['default_rate']} ({result.test['n']} loans)

## All candidates (before calibration)

{table(result.comparison)}

## Calibration by decile (out-of-time)

{table(result.calibration)}

## Stability (PSI, training months vs out-of-time months)

| variable | PSI | reading |
|---|---|---|
{drift}
"""


def score_frame(model, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(frame[FEATURES])[:, 1]
