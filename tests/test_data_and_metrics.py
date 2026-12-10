import numpy as np
import pytest
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from creditrisk import metrics
from creditrisk.data import TARGET, generate, time_split


def test_generation_is_reproducible_and_realistic():
    a, b = generate(5_000, seed=3), generate(5_000, seed=3)
    assert a.equals(b)
    assert 0.06 < a[TARGET].mean() < 0.15
    assert a["employment_years"].isna().mean() > 0.02  # gaps as in real forms
    assert not generate(5_000, seed=4).equals(a)


def test_time_split_never_lets_the_future_into_training(frame):
    train, valid, test = time_split(frame)
    assert train["application_month"].max() < valid["application_month"].min()
    assert valid["application_month"].max() < test["application_month"].min()
    assert len(train) + len(valid) + len(test) == len(frame)


def test_ks_matches_scipy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2_000)
    p = rng.random(2_000) + 0.3 * y
    assert metrics.ks(y, p) == pytest.approx(ks_2samp(p[y == 1], p[y == 0]).statistic)


def test_summary_gini_is_two_auc_minus_one():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 1_000)
    p = np.clip(rng.random(1_000) * 0.5 + 0.3 * y, 0, 1)
    s = metrics.summary(y, p)
    assert s["auc"] == round(roc_auc_score(y, p), 4)
    assert s["gini"] == pytest.approx(2 * s["auc"] - 1, abs=1e-4)


def test_psi_is_zero_for_the_same_population_and_grows_with_a_shift():
    rng = np.random.default_rng(2)
    base = rng.normal(0, 1, 20_000)
    assert metrics.psi(base, rng.normal(0, 1, 20_000)) < 0.01
    assert metrics.psi(base, rng.normal(0.5, 1, 20_000)) > 0.2


def test_score_scale_follows_the_points_to_double_the_odds():
    pd_at_base = 1 / (1 + metrics.BASE_ODDS)  # odds 50:1
    assert metrics.score_from_pd(pd_at_base) == metrics.BASE_SCORE
    pd_double = 1 / (1 + 2 * metrics.BASE_ODDS)
    assert metrics.score_from_pd(pd_double) - metrics.score_from_pd(pd_at_base) == metrics.PDO
    assert metrics.score_from_pd(0.3) < metrics.score_from_pd(0.03)


@pytest.mark.parametrize(("pd_value", "band"), [(0.01, "A"), (0.03, "B"), (0.07, "C"), (0.15, "D"), (0.6, "E")])
def test_risk_bands(pd_value, band):
    assert metrics.risk_band(pd_value) == band
