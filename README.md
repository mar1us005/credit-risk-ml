# credit-risk-ml: probability of default for retail loans

A complete credit-scoring model.

1. **Data:** loan applications (synthetic, see below).
2. **Features:** the ratios a credit analyst checks.
3. **Models:** three candidates (logistic regression, gradient boosting, a PyTorch neural network), trained and
   compared the same way.
4. **Selection and calibration:** the best model is chosen on later months, calibrated, then judged on the newest
   months it has never seen.
5. **Serving:** a FastAPI service returns the PD, a scorecard score, a risk band and the reasons behind the score.

**Stack:** Python · pandas · NumPy · scikit-learn · PyTorch · SciPy · FastAPI · pydantic · pytest · GitHub Actions

## Results (out-of-time test: 7,574 applications from the last 6 months)

| model | AUC validation | AUC out-of-time | Gini | KS | Brier |
|---|---|---|---|---|---|
| logistic regression (scorecard baseline) | 0.783 | 0.783 | 0.567 | 0.426 | 0.0785 |
| **gradient boosting (chosen)** | **0.794** | **0.788** | **0.577** | **0.440** | **0.0770** |
| neural network (PyTorch) | 0.792 | 0.787 | 0.573 | 0.438 | 0.0782 |

**Reading:**
- The flexible models beat the baseline by about one AUC point. They find the threshold and interaction effects that a
  linear model misses.
- The neural network is not better than gradient boosting on tabular data of this size, which is the usual result.
- Gradient boosting was chosen on the validation months only. The out-of-time numbers were never used for a decision.
- **Drift:** the model predicts a 9.3% average PD for the newest months, while 10.4% of those loans defaulted.
  Applications in the data get slowly riskier over time. The variables' PSI stays under 0.1, so the change is not in
  who applies but in how they repay. The model would need recalibrating on fresh months, and this is exactly what
  out-of-time testing is meant to catch.

CI retrains everything on every push and publishes the full report: the comparison, calibration by decile and PSI
per variable.

## Method

- **Time-based split.** Training on months 1–15, choosing and calibrating on months 16–18, testing on months 19–24.
  A random split would mix future and past and overstate the quality.
- **Features:**
  - Engineered ratios: payment-to-income (new and existing payments), loan to annual income, monthly annuity.
  - Missing answers are imputed with the training median, with a flag that the answer was missing.
  - Unknown categories are accepted.
  - Everything is learned on the training months only.
- **Candidates:** all three use the same pipeline. The PyTorch network is wrapped as a scikit-learn estimator, with
  AdamW, dropout, early stopping and a fixed seed, so it runs the same way every time.
- **Calibration:** Platt scaling on the validation months, so a PD of 8% means about 8 defaults per 100 loans.
- **Metrics:**
  - discrimination: AUC, Gini, KS;
  - calibration: Brier score and a table by decile;
  - stability: PSI of the score and of each variable between training and test months.
- **Scorecard scale:** 600 points at good:bad odds of 50:1, plus 20 points every time the odds double. Risk bands
  A–E by PD.
- **Reason codes:** each answer is replaced with a typical value, and the API reports the answers that raise the PD
  the most. This works for any model, including the neural network.

## API

```bash
pip install -e .
creditrisk train --out artifacts          # add --no-torch to skip the neural network
CREDITRISK_MODEL=artifacts/model.joblib uvicorn creditrisk.api:app
```

```text
POST /score
{"income_monthly": 9000, "employment_years": 2, "loan_amount": 150000, "term_months": 36,
 "existing_debt_payments": 2500, "past_delinquencies": 3, "credit_history_years": 1, "has_collateral": false,
 "purpose": "refinantare", "region": "Chisinau", "employment_type": "altul"}

→ {"pd": 0.8376, "score": 440, "band": "E",
   "reasons": [{"factor": "past delinquencies", "field": "past_delinquencies", "pd_increase": 0.137},
               {"factor": "loan amount", "field": "loan_amount", "pd_increase": 0.0966},
               {"factor": "monthly income", "field": "income_monthly", "pd_increase": 0.0612}],
   "model": "gradient_boosting", "model_version": "20261210004435"}
```

This is a real response from the chosen model. The tests check relationships (a riskier application gets a higher PD,
a lower score and a worse band) rather than exact numbers, which change when the model is retrained.

Validation refuses impossible values, unknown categories and **any field that is not in the model**, such as a
personal ID number. `GET /model` returns the model in use, its version and its test metrics.

## Data and responsible use

- **The data is synthetic** (`src/creditrisk/data.py`): real credit files are personal data and cannot be published.
  The default probability follows a known formula with non-linear effects, interactions, noise and a slow drift. The
  numbers above show the method works, not how a real portfolio behaves.
- **Protected attributes:** the model uses no age, sex or other protected attribute. Region is a feature; on real
  data, it would need to be checked for indirect discrimination before use.
- **Decision support:** a PD supports a credit decision, it does not make it.

## Tests

`pytest` runs 27 tests:

- **Data:** reproducible generation; the time split never lets the future into training.
- **Metrics:** KS against SciPy, Gini = 2·AUC − 1, PSI on known shifts, the score scale, the risk bands.
- **Choice and quality:**
  - the model is chosen on the validation months only;
  - useful out-of-time quality, and better than a constant guess;
  - risk rises by decile;
  - more delinquencies mean a higher PD for more than 95% of applicants.
- **Robustness:**
  - missing answers and unseen categories are scored;
  - preprocessing learns only from the training data.
- **PyTorch:** the network is deterministic and follows the scikit-learn contract.
- **API:** scoring, reason codes, optional fields, and refusing bad or extra input.

Author: **Dicusară Marius** · MIT licence
