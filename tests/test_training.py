import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from creditrisk.data import NUMERIC, TARGET, generate, time_split
from creditrisk.models import TorchMLPClassifier, candidates, preprocessing
from creditrisk.train import FEATURES, score_frame


def test_the_model_is_chosen_on_validation_months_only(trained):
    validation = trained.comparison[trained.comparison["split"] == "validation"]
    assert trained.chosen == validation.loc[validation["auc"].idxmax(), "model"]


def test_out_of_time_quality_is_useful(trained):
    assert trained.test["auc"] > 0.72
    assert trained.test["brier"] < trained.test["default_rate"] * (1 - trained.test["default_rate"])  # beats a constant guess
    assert abs(trained.test["mean_pd"] - trained.test["default_rate"]) < 0.03


def test_predicted_risk_rises_by_decile(trained):
    table = trained.calibration
    assert table["observed_rate"].iloc[-1] > 4 * table["observed_rate"].iloc[0]
    assert table["predicted_pd"].is_monotonic_increasing


def test_missing_answers_and_unknown_categories_are_scored(trained, frame):
    row = frame[FEATURES].head(3).copy()
    row.loc[:, NUMERIC[1]] = np.nan
    row.loc[:, "region"] = "Gagauzia"  # never seen in training
    p = score_frame(trained.model, row)
    assert np.all((p > 0) & (p < 1))


def test_more_delinquencies_means_higher_risk(trained, frame):
    sample = frame[FEATURES].sample(500, random_state=0)
    clean, late = sample.assign(past_delinquencies=0), sample.assign(past_delinquencies=3)
    assert (score_frame(trained.model, late) > score_frame(trained.model, clean)).mean() > 0.95


def test_preprocessing_learns_only_from_training_data():
    frame = generate(3_000, seed=5)
    train, _, test = time_split(frame)
    features = preprocessing().fit(train[FEATURES])
    medians = features[-1].named_transformers_["num"][0].statistics_
    assert medians[NUMERIC.index("income_monthly")] == pytest.approx(train["income_monthly"].median())
    assert features.transform(test[FEATURES]).shape[0] == len(test)


def test_neural_network_trains_and_is_deterministic():
    pytest.importorskip("torch")
    frame = generate(6_000, seed=9)
    train, _, test = time_split(frame)
    runs = []
    for _ in range(2):
        model = candidates(seed=1)["neural_network"].fit(train[FEATURES], train[TARGET])
        runs.append(model.predict_proba(test[FEATURES])[:, 1])
    assert np.allclose(runs[0], runs[1])
    assert np.all((runs[0] > 0) & (runs[0] < 1))
    assert roc_auc_score(test[TARGET], runs[0]) > 0.7


def test_torch_wrapper_follows_the_sklearn_contract():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, 4))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.5, 800) > 0).astype(int)
    model = TorchMLPClassifier(epochs=30).fit(X, y)
    assert model.predict_proba(X).shape == (800, 2)
    assert np.allclose(model.predict_proba(X).sum(axis=1), 1)
    assert (model.predict(X) == y).mean() > 0.8
