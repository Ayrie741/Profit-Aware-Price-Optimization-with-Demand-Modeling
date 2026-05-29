from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd


COLUMN_ALIASES: Dict[str, str] = {
    "Segment": "segment",
    "Country": "country",
    "Product": "product",
    "Discount Band": "discount",
    "discount": "discount",
    "Discount": "discount",
    "Units Sold": "quantity",
    "Quantity": "quantity",
    "Quantity Sold": "quantity",
    "Sale Price": "price",
    "price": "price",
    "Price": "price",
    "Manufacturing Price": "manufacturing_price",
    "Gross Sales": "gross_sales",
    "Discounts": "discount_amount",
    "Sales": "sales",
    "COGS": "cogs",
    "Profit": "profit",
    "Date": "date",
    "Month Number": "month_num",
    "Month Name": "month_name",
    "Year": "year",
    "mth_num": "month_num",
    "mth_name": "month_name",
    "yr": "year",
}


def clean_column_name(col: str) -> str:
    """Return a consistent snake_case column name for unknown columns."""
    return (
        str(col)
        .strip()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .lower()
    )


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common financial-sample fields to analysis-friendly names."""
    rename_map = {}
    for col in df.columns:
        rename_map[col] = COLUMN_ALIASES.get(col, clean_column_name(col))
    out = df.rename(columns=rename_map).copy()

    if "discount" in out.columns:
        out["discount"] = out["discount"].fillna("No Discount").astype(str)

    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        if "month_num" not in out.columns:
            out["month_num"] = out["date"].dt.month
        if "year" not in out.columns:
            out["year"] = out["date"].dt.year

    for col in ["quantity", "price", "sales", "profit", "cogs", "gross_sales", "manufacturing_price"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    required = {"product", "quantity", "price"}
    missing = sorted(required - set(out.columns))
    if missing:
        raise ValueError(f"Missing required columns after standardization: {missing}")

    return out


def load_financial_data(path: str | Path) -> pd.DataFrame:
    """Load the Excel file and standardize key fields."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}. Put financial_sample2.xlsx under data/raw/."
        )
    df = pd.read_excel(path)
    return standardize_columns(df)


def add_business_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create revenue, cost, margin and log features used in analysis."""
    out = df.copy()

    if "sales" not in out.columns:
        out["sales"] = out["price"] * out["quantity"]

    if "profit" in out.columns and "quantity" in out.columns:
        out["unit_profit"] = np.where(out["quantity"] > 0, out["profit"] / out["quantity"], np.nan)
    else:
        out["unit_profit"] = np.nan

    if "cogs" in out.columns:
        out["unit_cost"] = np.where(out["quantity"] > 0, out["cogs"] / out["quantity"], np.nan)
    elif "profit" in out.columns and "sales" in out.columns:
        out["unit_cost"] = np.where(out["quantity"] > 0, (out["sales"] - out["profit"]) / out["quantity"], np.nan)
    elif "manufacturing_price" in out.columns:
        out["unit_cost"] = out["manufacturing_price"]
    else:
        # Scenario assumption for datasets without explicit cost/profit.
        out["unit_cost"] = out.groupby("product")["price"].transform("median") * 0.70

    out["estimated_profit"] = (out["price"] - out["unit_cost"]) * out["quantity"]

    if "profit" not in out.columns:
        out["profit"] = out["estimated_profit"]

    # Recompute unit profit after the final profit field is defined.
    out["unit_profit"] = np.where(
        out["quantity"] > 0,
        out["profit"] / out["quantity"],
        np.nan
    )

    out["margin_rate"] = np.where(out["sales"] > 0, out["profit"] / out["sales"], np.nan)
    out["log_price"] = np.log(out["price"].clip(lower=1e-6))
    out["log_quantity"] = np.log(out["quantity"].clip(lower=1e-6))

    return out


def quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compact data-quality table for the notebook."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "unique": df.nunique(dropna=True),
    }).reset_index(names="column")
