"""Interactive Streamlit simulator for multi-store demand & inventory cost analysis."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import duckdb
import mlflow.lightgbm
import numpy as np
import pandas as pd
import streamlit as st

from src.models.features import (
    DEFAULT_HOLD_COST,
    DEFAULT_STOCKOUT_COST,
    compute_inventory_cost,
    compute_wape,
    prepare_features,
)

DB_PATH = ROOT_DIR / "data" / "warehouse.duckdb"
MLFLOW_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"
METRICS_PATH = ROOT_DIR / "docs" / "cv_metrics.json"
MODEL_URI = "models:/store_demand_forecaster/latest"

st.set_page_config(
    page_title="Multi-Store Demand & Inventory Simulator",
    layout="wide",
)


@st.cache_resource
def get_model():
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", MLFLOW_URI))
    return mlflow.lightgbm.load_model(os.getenv("MODEL_URI", MODEL_URI))


@st.cache_data
def get_store_ids() -> list[int]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        rows = con.execute(
            "SELECT DISTINCT store_id FROM marts.fct_store_features ORDER BY store_id"
        ).fetchall()
    finally:
        con.close()
    return [int(r[0]) for r in rows]


@st.cache_data
def load_store_history(store_id: int, last_n_days: int = 84) -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        df = con.execute(
            """
            SELECT *
            FROM marts.fct_store_features
            WHERE store_id = ?
            ORDER BY sales_date DESC
            LIMIT ?
            """,
            [store_id, last_n_days],
        ).df()
    finally:
        con.close()
    df["sales_date"] = pd.to_datetime(df["sales_date"])
    return df.sort_values("sales_date").reset_index(drop=True)


def main() -> None:
    st.title("Multi-Store Demand & Asymmetric Inventory Cost Simulator")
    st.caption(
        "Powered by DuckDB + dbt (35-day leak-free lag buffer), LightGBM Tweedie, and MLflow."
    )

    if not DB_PATH.exists():
        st.error(f"DuckDB warehouse not found at {DB_PATH}. Run ingestion and dbt first.")
        return

    store_ids = get_store_ids()
    model = get_model()

    with st.sidebar:
        st.header("Simulation Controls")
        selected_store = st.selectbox("Store ID", options=store_ids, index=0)
        horizon_days = st.slider("Evaluation Window (days)", 14, 84, 28, step=7)

        st.subheader("Asymmetric Inventory Penalties")
        hold_cost = st.slider(
            "Holding / Overstock Cost ($/unit)",
            min_value=0.25,
            max_value=5.00,
            value=DEFAULT_HOLD_COST,
            step=0.25,
        )
        stockout_cost = st.slider(
            "Stockout / Understock Cost ($/unit)",
            min_value=1.00,
            max_value=15.00,
            value=DEFAULT_STOCKOUT_COST,
            step=0.50,
        )
        safety_multiplier = st.slider(
            "Safety-Stock Order Multiplier",
            min_value=0.80,
            max_value=1.40,
            value=1.00,
            step=0.05,
            help="Scale forecast quantities to test asymmetric cost sensitivity.",
        )

    store_df = load_store_history(selected_store, last_n_days=horizon_days)
    X_store = prepare_features(store_df)
    raw_preds = np.clip(model.predict(X_store), 0.0, None)
    lgbm_preds = np.where(store_df["is_open"].to_numpy() == 0, 0.0, raw_preds) * safety_multiplier
    naive_preds = store_df["sales_lag_35"].to_numpy(dtype=float)
    actuals = store_df["target_sales"].to_numpy(dtype=float)

    lgbm_wape = compute_wape(actuals, lgbm_preds)
    naive_wape = compute_wape(actuals, naive_preds)
    lgbm_cost = compute_inventory_cost(
        actuals, lgbm_preds, hold_cost=hold_cost, stockout_cost=stockout_cost
    )
    naive_cost = compute_inventory_cost(
        actuals, naive_preds, hold_cost=hold_cost, stockout_cost=stockout_cost
    )
    cost_savings = naive_cost - lgbm_cost
    savings_pct = (cost_savings / naive_cost * 100.0) if naive_cost > 0 else 0.0

    meta = store_df.iloc[-1]
    st.info(
        f"**Store {selected_store}** | Store Type: `{meta['store_type']}` | "
        f"Assortment: `{meta['assortment']}` | "
        f"Competition Distance: `{meta['competition_distance']:.0f} m` | "
        f"Promo2: `{bool(meta['has_promo2'])}`"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "LightGBM WAPE",
        f"{lgbm_wape:.2%}",
        delta=f"{(lgbm_wape - naive_wape):.2%} vs Naive",
        delta_color="inverse",
    )
    c2.metric("Seasonal Naive WAPE", f"{naive_wape:.2%}")
    c3.metric(
        "LightGBM Inventory Cost",
        f"${lgbm_cost:,.2f}",
        delta=f"-${cost_savings:,.2f} ({savings_pct:.1f}%)" if cost_savings >= 0 else f"+${abs(cost_savings):,.2f}",
        delta_color="normal" if cost_savings >= 0 else "inverse",
    )
    c4.metric("Seasonal Naive Cost", f"${naive_cost:,.2f}")

    chart_df = pd.DataFrame(
        {
            "Actual Sales": actuals,
            "LightGBM Forecast": lgbm_preds,
            "Seasonal Naive (35d Lag)": naive_preds,
        },
        index=store_df["sales_date"],
    )
    st.subheader(f"Store {selected_store} — {len(store_df)}-Day Forecast Comparison")
    st.line_chart(chart_df)

    overstock_units = np.maximum(0.0, lgbm_preds - actuals)
    understock_units = np.maximum(0.0, actuals - lgbm_preds)
    detail_df = pd.DataFrame(
        {
            "Date": store_df["sales_date"].dt.strftime("%Y-%m-%d"),
            "Open": store_df["is_open"],
            "Promo": store_df["on_promotion"],
            "Actual Sales": np.round(actuals, 1),
            "LightGBM Forecast": np.round(lgbm_preds, 1),
            "Seasonal Naive": np.round(naive_preds, 1),
            "Overstock Cost ($)": np.round(overstock_units * hold_cost, 2),
            "Stockout Cost ($)": np.round(understock_units * stockout_cost, 2),
        }
    )
    with st.expander("Daily Forecast & Cost Breakdown Table", expanded=False):
        st.dataframe(detail_df, use_container_width=True, hide_index=True)

    if METRICS_PATH.exists():
        st.subheader("Global 3-Fold Expanding-Window CV Benchmark (All 1,115 Stores)")
        cv_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        folds_df = pd.DataFrame(cv_data["folds"])
        st.dataframe(folds_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
