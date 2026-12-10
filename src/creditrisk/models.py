"""Feature pipeline and the three candidate models: logistic regression (the scorecard baseline), gradient boosting and
a PyTorch neural network, each wrapped as a scikit-learn estimator so they are trained and evaluated the same way."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC, monthly_payment

DERIVED = ["payment_to_income", "loan_to_annual_income", "new_payment"]


def add_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    """The ratios a credit analyst looks at first; computed the same way in training and in the API."""
    out = frame.copy()
    payment = monthly_payment(out["loan_amount"], out["term_months"])
    income = out["income_monthly"].clip(lower=1)
    out["new_payment"] = payment
    out["payment_to_income"] = (payment + out["existing_debt_payments"]) / income
    out["loan_to_annual_income"] = out["loan_amount"] / (income * 12)
    return out


def preprocessing() -> Pipeline:
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    columns = ColumnTransformer([("num", numeric, NUMERIC + DERIVED), ("cat", categorical, CATEGORICAL)])
    return make_pipeline(FunctionTransformer(add_ratios), columns)


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """A small feed-forward network trained with AdamW and early stopping on a held-out 10%; deterministic per seed."""

    def __init__(self, hidden=(64, 32), dropout=0.1, epochs=80, batch_size=256, lr=1e-3, weight_decay=1e-4,
                 patience=8, random_state=0):
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.random_state = random_state

    def fit(self, X, y):
        import torch
        from torch import nn

        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        y = torch.as_tensor(np.asarray(y, dtype=np.float32))
        order = rng.permutation(len(X))
        cut = int(len(X) * 0.9)
        train, held = order[:cut], order[cut:]

        layers, width = [], X.shape[1]
        for size in self.hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(self.dropout)]
            width = size
        self.network_ = nn.Sequential(*layers, nn.Linear(width, 1))
        optimiser = torch.optim.AdamW(self.network_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()

        best, best_state, waited = np.inf, None, 0
        for _ in range(self.epochs):
            self.network_.train()
            shuffled = train[rng.permutation(len(train))]
            for start in range(0, len(shuffled), self.batch_size):
                batch = shuffled[start:start + self.batch_size]
                optimiser.zero_grad()
                loss = loss_fn(self.network_(X[batch]).squeeze(1), y[batch])
                loss.backward()
                optimiser.step()
            self.network_.eval()
            with torch.no_grad():
                held_loss = loss_fn(self.network_(X[held]).squeeze(1), y[held]).item()
            if held_loss < best - 1e-5:
                best, waited = held_loss, 0
                best_state = {k: v.clone() for k, v in self.network_.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.network_.load_state_dict(best_state)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        import torch

        self.network_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.network_(torch.as_tensor(np.asarray(X, dtype=np.float32))).squeeze(1)).numpy()
        return np.column_stack([1 - p, p]).astype(float)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def candidates(seed: int = 0, include_torch: bool = True) -> dict[str, Pipeline]:
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "gradient_boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
                                                            l2_regularization=1.0, early_stopping=True,
                                                            validation_fraction=0.1, random_state=seed),
    }
    if include_torch:
        models["neural_network"] = TorchMLPClassifier(random_state=seed)
    return {name: Pipeline([("features", preprocessing()), ("model", model)]) for name, model in models.items()}


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True
