from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


def product_unit_cost(df: pd.DataFrame) -> pd.Series:
    """Median unit cost by product, using explicit cost when available or scenario estimate."""
    if "unit_cost" not in df.columns:
        raise ValueError("unit_cost not found. Run add_business_features first.")
    return df.groupby("product")["unit_cost"].median()


def modal_or_median_context(g: pd.DataFrame, feature_cols: List[str]) -> dict:
    context = {}
    for col in feature_cols:
        if col == "price":
            continue
        if pd.api.types.is_numeric_dtype(g[col]):
            context[col] = g[col].dropna().median()
        else:
            mode = g[col].dropna().mode()
            context[col] = mode.iloc[0] if len(mode) else "Unknown"
    return context


def optimize_prices(
    model,
    df: pd.DataFrame,
    feature_cols: List[str],
    price_change_guardrail: float = 0.15,
    grid_size: int = 160,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Grid-search the recommended price for each product.

    Search range is intentionally constrained to reduce extrapolation:
    intersection of observed 5th-95th percentile and +/- guardrail around current median price.
    """
    cost = product_unit_cost(df)
    opt_rows = []
    curve_rows = []

    for product, g in df.groupby("product"):
        g = g.dropna(subset=["price", "quantity"])
        if g.empty:
            continue

        current_price = float(g["price"].median())
        p05, p95 = g["price"].quantile([0.05, 0.95]).astype(float)
        lower = max(float(p05), current_price * (1 - price_change_guardrail))
        upper = min(float(p95), current_price * (1 + price_change_guardrail))
        if lower >= upper:
            lower, upper = float(g["price"].min()), float(g["price"].max())
        grid = np.linspace(lower, upper, grid_size)

        context = modal_or_median_context(g, feature_cols)
        scenario = pd.DataFrame({"price": grid})
        for col, val in context.items():
            scenario[col] = val
        # Ensure feature order and product presence.
        if "product" in feature_cols:
            scenario["product"] = product
        scenario = scenario[feature_cols]

        pred_qty = np.clip(model.predict(scenario), 0, None)
        unit_cost = float(cost.loc[product])
        pred_revenue = grid * pred_qty
        pred_profit = (grid - unit_cost) * pred_qty

        curve = pd.DataFrame({
            "product": product,
            "price": grid,
            "pred_quantity": pred_qty,
            "unit_cost": unit_cost,
            "pred_revenue": pred_revenue,
            "pred_profit": pred_profit,
        })
        curve_rows.append(curve)

        baseline_qty = float(np.clip(model.predict(pd.DataFrame([{**context, "product": product, "price": current_price}])[feature_cols])[0], 0, None))
        baseline_profit = (current_price - unit_cost) * baseline_qty
        idx = int(np.argmax(pred_profit))
        best = curve.iloc[idx]
        opt_rows.append({
            "product": product,
            "current_median_price": current_price,
            "recommended_price": float(best["price"]),
            "price_change_%": (float(best["price"]) / current_price - 1) * 100,
            "unit_cost_est": unit_cost,
            "baseline_pred_quantity": baseline_qty,
            "recommended_pred_quantity": float(best["pred_quantity"]),
            "baseline_pred_profit": baseline_profit,
            "recommended_pred_profit": float(best["pred_profit"]),
            "expected_profit_uplift_%": (float(best["pred_profit"]) / baseline_profit - 1) * 100 if baseline_profit else np.nan,
            "search_price_min": lower,
            "search_price_max": upper,
        })

    return pd.DataFrame(opt_rows).sort_values("expected_profit_uplift_%", ascending=False), pd.concat(curve_rows, ignore_index=True)
