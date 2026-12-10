"""Synthetic loan applications with a known risk structure.

Real credit data is personal data and cannot be published, so the data set is generated. The default probability
follows a fixed formula with non-linear effects and interactions (so a flexible model has something to find), noise,
and a slow drift over time (so out-of-time evaluation is meaningful). Nothing here describes real people.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PURPOSES = ["consum", "auto", "renovare", "refinantare", "educatie"]
REGIONS = ["Chisinau", "Balti", "Nord", "Centru", "Sud"]
EMPLOYMENT = ["salariat", "antreprenor", "pensionar", "altul"]
TERMS = [12, 24, 36, 48, 60]
ANNUAL_RATE = 0.18
START = pd.Period("2024-01", freq="M")

NUMERIC = ["income_monthly", "employment_years", "loan_amount", "term_months", "existing_debt_payments",
           "past_delinquencies", "credit_history_years", "has_collateral"]
CATEGORICAL = ["purpose", "region", "employment_type"]
TARGET = "default_12m"


def monthly_payment(amount, term, annual_rate: float = ANNUAL_RATE):
    r = annual_rate / 12
    return amount * r / (1 - (1 + r) ** -np.asarray(term, dtype=float))


def generate(n: int = 30_000, months: int = 24, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    month_index = np.sort(rng.integers(0, months, n))
    employment_type = rng.choice(EMPLOYMENT, n, p=[0.68, 0.14, 0.12, 0.06])
    income = np.round(rng.lognormal(np.log(14_000), 0.5, n) * np.where(employment_type == "pensionar", 0.55, 1.0), -1)
    employment_years = np.round(rng.gamma(2.0, 3.0, n), 1)
    history = np.round(np.clip(employment_years + rng.normal(1, 3, n), 0, None), 1)
    term = rng.choice(TERMS, n, p=[0.15, 0.25, 0.3, 0.15, 0.15])
    loan = np.round(np.clip(rng.lognormal(np.log(income * 3.5), 0.6), 3_000, 500_000), -2)
    existing = np.round(income * rng.beta(1.2, 6, n) * (rng.random(n) < 0.55), -1)
    delinquencies = rng.poisson(0.35, n)
    collateral = (rng.random(n) < np.where(loan > 150_000, 0.6, 0.12)).astype(int)
    purpose = rng.choice(PURPOSES, n, p=[0.45, 0.15, 0.2, 0.12, 0.08])
    region = rng.choice(REGIONS, n, p=[0.42, 0.13, 0.15, 0.15, 0.15])

    pti = (monthly_payment(loan, term) + existing) / income
    logit = (
        -2.35
        + 2.4 * (pti - 0.35)
        + 1.4 * (pti > 0.6)                                   # a threshold effect, not a straight line
        + 0.55 * delinquencies
        + 0.9 * delinquencies * (history < 2)                 # missed payments matter more with a short history
        + 0.8 * ((employment_type == "antreprenor") & (collateral == 0) & (loan > 100_000))  # unsecured large business-owner loans
        - 0.09 * np.minimum(employment_years, 10)
        - 0.05 * np.minimum(history, 15)
        - 0.55 * collateral
        + np.select([purpose == "refinantare", purpose == "consum", purpose == "auto"], [0.45, 0.2, -0.25], 0.0)
        + np.select([employment_type == "antreprenor", employment_type == "altul"], [0.35, 0.6], 0.0)
        + 0.012 * month_index                                 # slow drift: later applications are slightly riskier
        + rng.normal(0, 0.35, n)
    )
    default = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    frame = pd.DataFrame({
        "application_id": [f"A{i:06d}" for i in range(1, n + 1)],
        "application_month": [str(START + int(m)) for m in month_index],
        "income_monthly": income,
        "employment_years": employment_years,
        "loan_amount": loan,
        "term_months": term,
        "existing_debt_payments": existing,
        "past_delinquencies": delinquencies,
        "credit_history_years": history,
        "has_collateral": collateral,
        "purpose": purpose,
        "region": region,
        "employment_type": employment_type,
        TARGET: default,
    })
    # Gaps as in real application forms.
    frame.loc[rng.random(n) < 0.05, "employment_years"] = np.nan
    frame.loc[rng.random(n) < 0.03, "credit_history_years"] = np.nan
    return frame


def time_split(frame: pd.DataFrame, valid_from: str = "2025-04", test_from: str = "2025-07"):
    """Train on the oldest months, calibrate and choose on the next ones, judge on the newest (out of time)."""
    month = frame["application_month"]
    return (frame[month < valid_from].copy(), frame[(month >= valid_from) & (month < test_from)].copy(),
            frame[month >= test_from].copy())
