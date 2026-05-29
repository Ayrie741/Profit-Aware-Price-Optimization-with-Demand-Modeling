from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer


def smape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denom > 0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100)


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "SMAPE_%": smape(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def split_train_test(df: pd.DataFrame, date_col: str = "date", test_frac: float = 0.25):
    """Time-based split when a date column exists; otherwise deterministic row-order split."""
    if date_col in df.columns and df[date_col].notna().any():
        ordered = df.sort_values(date_col).reset_index(drop=True)
    else:
        ordered = df.reset_index(drop=True)
    cut = int(len(ordered) * (1 - test_frac))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    candidates = ["price", "product", "discount", "segment", "country", "month_num", "year"]
    return [c for c in candidates if c in df.columns]


def build_preprocessor(feature_cols: List[str]):
    categorical = [c for c in feature_cols if c in {"product", "discount", "segment", "country"}]
    numeric = [c for c in feature_cols if c not in categorical]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ],
        remainder="drop",
    )


def build_models(feature_cols: List[str]) -> Dict[str, Pipeline]:
    pre = build_preprocessor(feature_cols)
    models = {
        "Ridge baseline": Pipeline([
            ("prep", pre),
            ("model", Ridge(alpha=2.0))
        ]),
        "Random Forest": Pipeline([
            ("prep", pre),
            ("model", RandomForestRegressor(n_estimators=350, min_samples_leaf=5, random_state=42, n_jobs=-1))
        ]),
        "Gradient Boosting": Pipeline([
            ("prep", pre),
            ("model", HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, l2_regularization=0.05, random_state=42))
        ]),
    }
    return models


def evaluate_models(train: pd.DataFrame, test: pd.DataFrame, feature_cols: List[str], target_col: str = "quantity"):
    X_train, y_train = train[feature_cols], train[target_col]
    X_test, y_test = test[feature_cols], test[target_col]
    rows = []
    fitted = {}
    for name, model in build_models(feature_cols).items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        row = {"model": name, **regression_metrics(y_test, pred)}
        rows.append(row)
        fitted[name] = model
    metrics = pd.DataFrame(rows).sort_values(["SMAPE_%", "RMSE"]).reset_index(drop=True)
    best_name = metrics.loc[0, "model"]
    return metrics, fitted, best_name


def elasticity_by_product(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate product-level elasticity using log(quantity) ~ log(price).
    This is a diagnostic association, not a causal claim.
    """
    rows = []
    for product, g in df.dropna(subset=["log_price", "log_quantity"]).groupby("product"):
        if len(g) < 8 or g["price"].nunique() < 3:
            continue
        x = g["log_price"].to_numpy()
        y = g["log_quantity"].to_numpy()
        beta, alpha = np.polyfit(x, y, deg=1)
        corr = np.corrcoef(x, y)[0, 1]
        rows.append({
            "product": product,
            "elasticity_log_log": beta,
            "price_quantity_corr": corr,
            "n_obs": len(g),
            "price_min": g["price"].min(),
            "price_max": g["price"].max(),
        })
    return pd.DataFrame(rows).sort_values("elasticity_log_log")
