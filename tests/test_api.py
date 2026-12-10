import pytest
from fastapi.testclient import TestClient

from creditrisk import api

SAFE = {"income_monthly": 25_000, "employment_years": 8, "loan_amount": 40_000, "term_months": 36,
        "existing_debt_payments": 0, "past_delinquencies": 0, "credit_history_years": 10, "has_collateral": False,
        "purpose": "auto", "region": "Chisinau", "employment_type": "salariat"}
RISKY = {**SAFE, "income_monthly": 9_000, "loan_amount": 150_000, "existing_debt_payments": 2_500,
         "past_delinquencies": 3, "credit_history_years": 1, "purpose": "refinantare", "employment_type": "altul"}


@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setenv("CREDITRISK_MODEL", str(model_path))
    api.bundle.cache_clear()
    yield TestClient(api.app)
    api.bundle.cache_clear()


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/model").json()
    assert info["model"] in {"logistic_regression", "gradient_boosting", "neural_network"} and info["out_of_time_test"]["auc"] > 0.7


def test_a_risky_application_scores_worse_and_says_why(client):
    safe, risky = client.post("/score", json=SAFE).json(), client.post("/score", json=RISKY).json()
    assert 0 < safe["pd"] < risky["pd"] < 1
    assert safe["score"] > risky["score"]
    assert safe["band"] < risky["band"]
    fields = [r["field"] for r in risky["reasons"]]
    assert fields and "past_delinquencies" in fields
    assert all(r["pd_increase"] > 0 for r in risky["reasons"])


def test_unanswered_optional_fields_are_accepted(client):
    body = {**SAFE, "employment_years": None, "credit_history_years": None}
    assert client.post("/score", json=body).status_code == 200


@pytest.mark.parametrize("change", [{"income_monthly": -1}, {"term_months": 0}, {"region": "Paris"},
                                    {"past_delinquencies": "many"}, {"idnp": "2001234567890"}])
def test_invalid_or_unexpected_input_is_refused(client, change):
    assert client.post("/score", json={**SAFE, **change}).status_code == 422
