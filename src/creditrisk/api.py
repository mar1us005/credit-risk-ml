"""Scoring API: one loan application in, probability of default, score, risk band and reason codes out."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from . import metrics
from .data import EMPLOYMENT, PURPOSES, REGIONS
from .explain import reasons

app = FastAPI(title="Credit risk scoring", version="1.0.0")


class Application(BaseModel):
    model_config = ConfigDict(extra="forbid")

    income_monthly: float = Field(gt=0, le=10_000_000, description="net monthly income, MDL")
    employment_years: float | None = Field(default=None, ge=0, le=60)
    loan_amount: float = Field(ge=1_000, le=5_000_000)
    term_months: int = Field(ge=6, le=120)
    existing_debt_payments: float = Field(ge=0, le=10_000_000, description="monthly payments on other loans, MDL")
    past_delinquencies: int = Field(ge=0, le=50)
    credit_history_years: float | None = Field(default=None, ge=0, le=80)
    has_collateral: bool
    purpose: Literal[tuple(PURPOSES)]
    region: Literal[tuple(REGIONS)]
    employment_type: Literal[tuple(EMPLOYMENT)]


class Reason(BaseModel):
    factor: str
    field: str
    pd_increase: float


class Decision(BaseModel):
    pd: float
    score: int
    band: str
    reasons: list[Reason]
    model: str
    model_version: str


@lru_cache(maxsize=1)
def bundle() -> dict:
    return joblib.load(os.environ.get("CREDITRISK_MODEL", "artifacts/model.joblib"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model")
def model_info() -> dict:
    b = bundle()
    return {"model": b["chosen"], "version": b["version"], "out_of_time_test": b["test"]}


@app.post("/score", response_model=Decision)
def score(application: Application) -> Decision:
    b = bundle()
    row = pd.DataFrame([application.model_dump()])
    row["has_collateral"] = row["has_collateral"].astype(int)
    row = row.astype({c: float for c in ("employment_years", "credit_history_years")})
    pd_value = float(b["model"].predict_proba(row[b["features"]])[:, 1][0])
    return Decision(pd=round(pd_value, 4), score=int(metrics.score_from_pd(pd_value)), band=metrics.risk_band(pd_value),
                    reasons=reasons(b["model"], row, b["reference"], b["features"]), model=b["chosen"],
                    model_version=b["version"])
