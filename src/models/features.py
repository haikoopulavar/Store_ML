"""Shared feature definitions, categorical encoding, and evaluation metrics."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

FEATURE_COLS: Final[list[str]] = [
    "store_id",
    "on_promotion",
    "is_open",
    "is_state_holiday",
    "is_school_holiday",
    "store_type",
    "assortment",
    "competition_distance",
    "has_promo2",
    "day_of_week",
    "month_of_year",
    "dow_sin",
    "dow_cos",
    "is_payday_window",
    "sales_lag_35",
    "sales_lag_42",
    "rolling_mean_7d_lag35",
    "rolling_mean_28d_lag35",
    "rolling_std_28d_lag35",
    "promo_days_last_14d_lag35",
]

CAT_COLS: Final[list[str]] = [
    "store_id",
    "store_type",
    "assortment",
    "day_of_week",
    "month_of_year",
]

TARGET_COL: Final[str] = "target_sales"

DEFAULT_HOLD_COST: Final[float] = 1.50
DEFAULT_STOCKOUT_COST: Final[float] = 5.00

CATEGORY_LEVELS: Final[dict[str, list]] = {
    "store_id": list(range(1, 1116)),
    "store_type": ["a", "b", "c", "d"],
    "assortment": ["a", "b", "c"],
    "day_of_week": list(range(7)),
    "month_of_year": list(range(1, 13)),
}


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of FEATURE_COLS with deterministic categorical dtypes."""
    out = df[FEATURE_COLS].copy()
    for col, levels in CATEGORY_LEVELS.items():
        if col in ("store_id", "day_of_week", "month_of_year"):
            out[col] = pd.Categorical(out[col].astype(int), categories=levels)
        else:
            out[col] = pd.Categorical(out[col].astype(str), categories=levels)
    return out


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error: sum(|y - yhat|) / sum(|y|)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    denom = float(np.sum(np.abs(y_true_arr)))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(np.abs(y_true_arr - y_pred_arr)) / denom)


def compute_inventory_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    hold_cost: float = DEFAULT_HOLD_COST,
    stockout_cost: float = DEFAULT_STOCKOUT_COST,
) -> float:
    """Asymmetric inventory error cost ($) across overstock and stockout units."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    overstock = np.maximum(0.0, y_pred_arr - y_true_arr)
    understock = np.maximum(0.0, y_true_arr - y_pred_arr)
    return float(np.sum(hold_cost * overstock + stockout_cost * understock))
