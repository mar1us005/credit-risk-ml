"""Credit-risk model metrics: discrimination (AUC, Gini, KS), calibration (Brier, deciles), stability (PSI), score scale."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

PDO = 20          # points to double the odds
BASE_SCORE = 600  # score at the base odds
BASE_ODDS = 50    # good:bad odds of 50:1 at the base score


def ks(y, p) -> float:
    """Kolmogorov-Smirnov: the largest gap between the score distributions of good and bad loans."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    thresholds = np.unique(p)
    bad = np.searchsorted(np.sort(p[y == 1]), thresholds, side="right") / max((y == 1).sum(), 1)
    good = np.searchsorted(np.sort(p[y == 0]), thresholds, side="right") / max((y == 0).sum(), 1)
    return float(np.max(np.abs(bad - good)))


def summary(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(ks(y, p), 4),
            "brier": round(brier_score_loss(y, p), 4), "mean_pd": round(float(np.mean(p)), 4),
            "default_rate": round(float(np.mean(y)), 4), "n": len(y)}


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p, dtype=float)})
    frame["decile"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False) + 1
    table = frame.groupby("decile").agg(loans=("y", "size"), predicted_pd=("p", "mean"), observed_rate=("y", "mean"))
    return table.round(4).reset_index()


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index of a variable between a reference sample and a newer one (bins from the reference)."""
    expected, actual = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def score_from_pd(pd_value):
    """Scorecard points: BASE_SCORE at odds BASE_ODDS:1, +PDO points every time the good:bad odds double."""
    pd_value = np.clip(np.asarray(pd_value, dtype=float), 1e-6, 1 - 1e-6)
    factor = PDO / np.log(2)
    return np.round(BASE_SCORE - factor * np.log(BASE_ODDS) + factor * np.log((1 - pd_value) / pd_value)).astype(int)


BANDS = [(0.02, "A"), (0.05, "B"), (0.10, "C"), (0.20, "D"), (1.01, "E")]


def risk_band(pd_value: float) -> str:
    return next(band for limit, band in BANDS if pd_value < limit)
