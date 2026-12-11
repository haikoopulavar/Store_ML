"""Temporal data leakage audit for marts.fct_store_features."""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MART_SQL_PATH = REPO_ROOT / "dbt_features" / "models" / "marts" / "fct_store_features.sql"
WAREHOUSE_PATH = REPO_ROOT / "data" / "warehouse.duckdb"

LAGGED_FEATURES = [
    "sales_lag_35",
    "sales_lag_42",
    "rolling_mean_7d_lag35",
    "rolling_mean_28d_lag35",
    "rolling_std_28d_lag35",
    "promo_days_last_14d_lag35",
]


def _render_mart_sql(staging_table: str = "stg_daily_sales") -> str:
    raw_sql = MART_SQL_PATH.read_text(encoding="utf-8")
    sql = re.sub(r"\{\{\s*config\([^}]*\)\s*\}\}", "", raw_sql)
    sql = re.sub(r"\{\{\s*ref\(['\"]stg_daily_sales['\"]\)\s*\}\}", staging_table, sql)
    return sql.strip()


def _make_synthetic_staging(n_days: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    frames = []
    for store_id in (1, 2):
        dow = dates.day_of_week
        frames.append(
            pd.DataFrame(
                {
                    "sales_date": dates,
                    "store_id": store_id,
                    "target_sales": rng.uniform(1000.0, 5000.0, size=n_days),
                    "on_promotion": rng.integers(0, 2, size=n_days),
                    "is_open": 1,
                    "is_state_holiday": 0,
                    "is_school_holiday": 0,
                    "store_type": "a",
                    "assortment": "a",
                    "competition_distance": 500.0,
                    "has_promo2": 0,
                    "day_of_week": dow,
                    "month_of_year": dates.month,
                    "dow_sin": np.sin(2 * np.pi * dow / 7.0),
                    "dow_cos": np.cos(2 * np.pi * dow / 7.0),
                    "is_payday_window": np.where(dates.day.isin([1, 2, 15, 16]), 1, 0),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_perturbation_invariance_35d_buffer() -> None:
    """Future sales/promo spikes must not alter features prior to spike_date + 35 days."""
    mart_sql = _render_mart_sql("stg_daily_sales")
    clean_input = _make_synthetic_staging(n_days=120)

    spike_date = pd.Timestamp("2025-02-20")
    perturbed_input = clean_input.copy()
    spike_mask = (perturbed_input["store_id"] == 1) & (
        perturbed_input["sales_date"] == spike_date
    )
    perturbed_input.loc[spike_mask, "target_sales"] = 999999.0
    perturbed_input.loc[spike_mask, "on_promotion"] = 999

    con = duckdb.connect(":memory:")
    try:
        con.register("stg_daily_sales", clean_input)
        clean_out = con.execute(
            f"SELECT * FROM ({mart_sql}) ORDER BY store_id, sales_date"
        ).df()

        con.register("stg_daily_sales", perturbed_input)
        perturbed_out = con.execute(
            f"SELECT * FROM ({mart_sql}) ORDER BY store_id, sales_date"
        ).df()
    finally:
        con.close()

    # 1. Store 1 rows strictly before spike_date + 35 days must be identical
    store1_safe = (clean_out["store_id"] == 1) & (
        pd.to_datetime(clean_out["sales_date"]) < (spike_date + pd.Timedelta(days=35))
    )
    assert store1_safe.sum() > 0
    for col in LAGGED_FEATURES:
        pd.testing.assert_series_equal(
            clean_out.loc[store1_safe, col].reset_index(drop=True),
            perturbed_out.loc[store1_safe, col].reset_index(drop=True),
            check_names=False,
        )

    # 2. Boundary check: at exactly spike_date + 35 days, sales_lag_35 reflects the spike
    boundary_mask = (perturbed_out["store_id"] == 1) & (
        pd.to_datetime(perturbed_out["sales_date"]) == (spike_date + pd.Timedelta(days=35))
    )
    assert boundary_mask.sum() == 1
    assert float(perturbed_out.loc[boundary_mask, "sales_lag_35"].iloc[0]) == 999999.0

    # 3. Partition isolation: Store 2 must be identical across all dates
    store2_mask = clean_out["store_id"] == 2
    for col in LAGGED_FEATURES:
        pd.testing.assert_series_equal(
            clean_out.loc[store2_mask, col].reset_index(drop=True),
            perturbed_out.loc[store2_mask, col].reset_index(drop=True),
            check_names=False,
        )


def test_materialized_feature_mart_integrity() -> None:
    """Verify marts.fct_store_features in warehouse.duckdb has valid lag alignment."""
    assert WAREHOUSE_PATH.exists(), f"Warehouse not found at {WAREHOUSE_PATH}"
    con = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    try:
        row_count = con.execute(
            "SELECT COUNT(*) FROM marts.fct_store_features"
        ).fetchone()[0]
        assert row_count > 900_000

        null_lags = con.execute(
            """
            SELECT
                SUM(CASE WHEN sales_lag_35 IS NULL THEN 1 ELSE 0 END),
                SUM(CASE WHEN sales_lag_42 IS NULL THEN 1 ELSE 0 END),
                SUM(CASE WHEN rolling_mean_7d_lag35 IS NULL THEN 1 ELSE 0 END),
                SUM(CASE WHEN rolling_mean_28d_lag35 IS NULL THEN 1 ELSE 0 END),
                SUM(CASE WHEN rolling_std_28d_lag35 IS NULL THEN 1 ELSE 0 END),
                SUM(CASE WHEN promo_days_last_14d_lag35 IS NULL THEN 1 ELSE 0 END)
            FROM marts.fct_store_features
            """
        ).fetchone()
        assert all(n == 0 for n in null_lags), f"Unexpected nulls in lagged features: {null_lags}"

        # Check Store 1 exact 35-day lag alignment against raw.train
        mismatch_count = con.execute(
            """
            SELECT COUNT(*)
            FROM marts.fct_store_features f
            JOIN raw.train t
              ON f.store_id = t.Store
             AND f.sales_date = CAST(t.Date AS DATE) + INTERVAL 35 DAY
            WHERE f.store_id = 1
              AND ABS(f.sales_lag_35 - COALESCE(t.Sales, 0.0)) > 1e-6
            """
        ).fetchone()[0]
        assert mismatch_count == 0
    finally:
        con.close()
