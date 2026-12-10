"""Reason codes: which answers in the application raise the PD most, found by replacing each one with a typical value
(the training median or most common category) and measuring how much the PD falls. Works for any model."""
from __future__ import annotations

import pandas as pd

LABELS = {
    "income_monthly": "monthly income",
    "employment_years": "years in employment",
    "loan_amount": "loan amount",
    "term_months": "loan term",
    "existing_debt_payments": "existing debt payments",
    "past_delinquencies": "past delinquencies",
    "credit_history_years": "length of credit history",
    "has_collateral": "collateral",
    "purpose": "loan purpose",
    "region": "region",
    "employment_type": "employment type",
}


def reasons(model, application: pd.DataFrame, reference: dict, features: list[str], top: int = 3) -> list[dict]:
    base = float(model.predict_proba(application[features])[:, 1][0])
    variants = []
    for column in features:
        if pd.isna(application[column].iloc[0]) or application[column].iloc[0] == reference[column]:
            continue
        changed = application.copy()
        changed[column] = reference[column]
        variants.append((column, changed))
    if not variants:
        return []
    pds = model.predict_proba(pd.concat([v for _, v in variants])[features])[:, 1]
    effects = sorted(((base - float(p), column) for (column, _), p in zip(variants, pds)), reverse=True)
    return [{"factor": LABELS[c], "field": c, "pd_increase": round(e, 4)} for e, c in effects[:top] if e > 0.001]
