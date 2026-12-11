"""Train LightGBM Tweedie demand forecaster with expanding-window CV, MLflow, and SHAP."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import duckdb
import lightgbm as lgb
import matplotlib
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import shap
from mlflow.models import infer_signature

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.features import (
    CAT_COLS,
    DEFAULT_HOLD_COST,
    DEFAULT_STOCKOUT_COST,
    TARGET_COL,
    compute_inventory_cost,
    compute_wape,
    prepare_features,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "warehouse.duckdb"
DEFAULT_MLFLOW_URI = f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
DEFAULT_DOCS_DIR = REPO_ROOT / "docs"
REGISTERED_MODEL_NAME = "store_demand_forecaster"
EXPERIMENT_NAME = "rossmann_demand_forecasting"


def get_expanding_splits(
    data: pd.DataFrame,
    n_folds: int = 3,
    val_days: int = 28,
    gap_days: int = 7,
) -> list[tuple[pd.Index, pd.Index, str, str]]:
    """Generate expanding-window temporal CV splits with a gap buffer."""
    unique_dates = np.sort(pd.to_datetime(data["sales_date"]).unique())
    splits: list[tuple[pd.Index, pd.Index, str, str]] = []
    sales_dates = pd.to_datetime(data["sales_date"])

    for fold in range(n_folds, 0, -1):
        val_end_idx = len(unique_dates) - (fold - 1) * val_days
        val_start_idx = val_end_idx - val_days
        train_end_idx = val_start_idx - gap_days
        if train_end_idx <= 0:
            raise ValueError("Not enough historical dates for requested CV folds.")

        train_cutoff = unique_dates[train_end_idx - 1]
        val_start = unique_dates[val_start_idx]
        val_end = unique_dates[val_end_idx - 1]

        train_idx = data.index[sales_dates <= train_cutoff]
        val_idx = data.index[(sales_dates >= val_start) & (sales_dates <= val_end)]
        splits.append(
            (
                train_idx,
                val_idx,
                pd.Timestamp(val_start).strftime("%Y-%m-%d"),
                pd.Timestamp(val_end).strftime("%Y-%m-%d"),
            )
        )
    return splits


def generate_shap_plot(
    model: lgb.LGBMRegressor,
    X_sample: pd.DataFrame,
    output_path: Path,
) -> None:
    """Compute SHAP values via TreeExplainer and save summary beeswarm plot."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("SHAP Global Feature Attribution — LightGBM Tweedie Forecaster")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def generate_store1_plot(
    val_meta: pd.DataFrame,
    y_true: np.ndarray,
    lgbm_preds: np.ndarray,
    naive_preds: np.ndarray,
    output_path: Path,
) -> None:
    """Plot Store 1 28-day holdout actuals vs LightGBM and Seasonal Naive forecasts."""
    plot_df = val_meta.copy()
    plot_df["actual_sales"] = y_true
    plot_df["lgbm_forecast"] = lgbm_preds
    plot_df["naive_forecast"] = naive_preds
    store1_df = plot_df[plot_df["store_id"] == 1].sort_values("sales_date")

    plt.figure(figsize=(12, 4.5))
    plt.plot(
        store1_df["sales_date"],
        store1_df["actual_sales"],
        label="Actual Sales",
        marker="o",
        linewidth=2,
    )
    plt.plot(
        store1_df["sales_date"],
        store1_df["lgbm_forecast"],
        label="LightGBM Tweedie Forecast",
        linestyle="--",
        marker="x",
        linewidth=2,
    )
    plt.plot(
        store1_df["sales_date"],
        store1_df["naive_forecast"],
        label="Seasonal Naive (35d Lag)",
        linestyle=":",
        alpha=0.85,
    )
    plt.title("Store 1 — 28-Day Holdout Forecast vs. Actual Sales")
    plt.xlabel("Date")
    plt.ylabel("Daily Sales")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def train_and_evaluate(
    db_path: Path = DEFAULT_DB_PATH,
    mlflow_uri: str = DEFAULT_MLFLOW_URI,
    docs_dir: Path = DEFAULT_DOCS_DIR,
) -> dict:
    """Run expanding-window CV, log to MLflow, register model, and save plots."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    docs_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute(
            "SELECT * FROM marts.fct_store_features ORDER BY sales_date, store_id"
        ).df()
    finally:
        con.close()

    df["sales_date"] = pd.to_datetime(df["sales_date"])
    X_all = prepare_features(df)
    y_all = df[TARGET_COL].astype(float)

    params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.2,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 50,
        "n_estimators": 600,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    n_folds, val_days, gap_days = 3, 28, 7
    splits = get_expanding_splits(df, n_folds=n_folds, val_days=val_days, gap_days=gap_days)

    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    fold_results: list[dict] = []
    final_model: lgb.LGBMRegressor | None = None
    last_val_idx: pd.Index | None = None
    last_preds: np.ndarray | None = None
    last_naive: np.ndarray | None = None

    with mlflow.start_run(run_name="seasonal_naive_35d") as naive_run:
        mlflow.log_params(
            {
                "model_type": "seasonal_naive_35d",
                "lag_days": 35,
                "n_folds": n_folds,
                "val_days": val_days,
                "gap_days": gap_days,
                "hold_cost": DEFAULT_HOLD_COST,
                "stockout_cost": DEFAULT_STOCKOUT_COST,
            }
        )
        naive_wapes, naive_costs = [], []
        for fold_num, (_, val_idx, val_start, val_end) in enumerate(splits, start=1):
            y_val = y_all.loc[val_idx].to_numpy()
            naive_preds = X_all.loc[val_idx, "sales_lag_35"].to_numpy(dtype=float)
            wape = compute_wape(y_val, naive_preds)
            cost = compute_inventory_cost(y_val, naive_preds)
            naive_wapes.append(wape)
            naive_costs.append(cost)
            mlflow.log_metric(f"fold_{fold_num}_wape", wape)
            mlflow.log_metric(f"fold_{fold_num}_cost", cost)
        mlflow.log_metric("cv_wape", float(np.mean(naive_wapes)))
        mlflow.log_metric("cv_inventory_cost", float(np.mean(naive_costs)))
        naive_run_id = naive_run.info.run_id

    with mlflow.start_run(run_name="lgbm_tweedie_expanding_cv") as lgbm_run:
        mlflow.log_params(
            {
                **params,
                "n_folds": n_folds,
                "val_days": val_days,
                "gap_days": gap_days,
                "hold_cost": DEFAULT_HOLD_COST,
                "stockout_cost": DEFAULT_STOCKOUT_COST,
            }
        )

        for fold_num, (train_idx, val_idx, val_start, val_end) in enumerate(splits, start=1):
            X_train, y_train = X_all.loc[train_idx], y_all.loc[train_idx]
            X_val, y_val = X_all.loc[val_idx], y_all.loc[val_idx]

            y_val_arr = y_val.to_numpy()
            naive_preds = X_val["sales_lag_35"].to_numpy(dtype=float)
            naive_wape = compute_wape(y_val_arr, naive_preds)
            naive_cost = compute_inventory_cost(y_val_arr, naive_preds)

            model = lgb.LGBMRegressor(**params)
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                categorical_feature=CAT_COLS,
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            preds = np.clip(model.predict(X_val), 0.0, None)
            lgbm_wape = compute_wape(y_val_arr, preds)
            lgbm_cost = compute_inventory_cost(y_val_arr, preds)

            mlflow.log_metric(f"fold_{fold_num}_naive_wape", naive_wape)
            mlflow.log_metric(f"fold_{fold_num}_lgbm_wape", lgbm_wape)
            mlflow.log_metric(f"fold_{fold_num}_naive_cost", naive_cost)
            mlflow.log_metric(f"fold_{fold_num}_lgbm_cost", lgbm_cost)

            fold_results.append(
                {
                    "fold": fold_num,
                    "val_start": val_start,
                    "val_end": val_end,
                    "train_rows": len(train_idx),
                    "val_rows": len(val_idx),
                    "naive_wape": round(naive_wape, 4),
                    "lgbm_wape": round(lgbm_wape, 4),
                    "naive_cost_usd": round(naive_cost, 2),
                    "lgbm_cost_usd": round(lgbm_cost, 2),
                }
            )
            final_model = model
            last_val_idx = val_idx
            last_preds = preds
            last_naive = naive_preds

        assert final_model is not None and last_val_idx is not None
        assert last_preds is not None and last_naive is not None

        mean_naive_wape = float(np.mean([r["naive_wape"] for r in fold_results]))
        mean_lgbm_wape = float(np.mean([r["lgbm_wape"] for r in fold_results]))
        mean_naive_cost = float(np.mean([r["naive_cost_usd"] for r in fold_results]))
        mean_lgbm_cost = float(np.mean([r["lgbm_cost_usd"] for r in fold_results]))
        wape_lift_pct = ((mean_naive_wape - mean_lgbm_wape) / mean_naive_wape) * 100.0
        cost_savings_usd = mean_naive_cost - mean_lgbm_cost
        cost_savings_pct = (cost_savings_usd / mean_naive_cost) * 100.0

        mlflow.log_metric("cv_naive_wape", mean_naive_wape)
        mlflow.log_metric("cv_lgbm_wape", mean_lgbm_wape)
        mlflow.log_metric("cv_naive_cost", mean_naive_cost)
        mlflow.log_metric("cv_lgbm_cost", mean_lgbm_cost)
        mlflow.log_metric("wape_lift_pct", wape_lift_pct)
        mlflow.log_metric("cost_savings_usd", cost_savings_usd)
        mlflow.log_metric("cost_savings_pct", cost_savings_pct)

        shap_path = docs_dir / "shap_summary.png"
        forecast_path = docs_dir / "store1_forecast.png"

        sample_val = X_all.loc[last_val_idx].sample(
            n=min(2000, len(last_val_idx)), random_state=42
        )
        generate_shap_plot(final_model, sample_val, shap_path)
        generate_store1_plot(
            val_meta=df.loc[last_val_idx, ["sales_date", "store_id"]],
            y_true=y_all.loc[last_val_idx].to_numpy(),
            lgbm_preds=last_preds,
            naive_preds=last_naive,
            output_path=forecast_path,
        )

        mlflow.log_artifact(str(shap_path), artifact_path="plots")
        mlflow.log_artifact(str(forecast_path), artifact_path="plots")

        sample_in = X_all.head(5)
        signature = infer_signature(sample_in, np.clip(final_model.predict(sample_in), 0.0, None))
        mlflow.lightgbm.log_model(
            final_model,
            name="model",
            signature=signature,
            registered_model_name=REGISTERED_MODEL_NAME,
        )
        lgbm_run_id = lgbm_run.info.run_id

    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "registered_model_name": REGISTERED_MODEL_NAME,
        "naive_run_id": naive_run_id,
        "lgbm_run_id": lgbm_run_id,
        "folds": fold_results,
        "mean_naive_wape": round(mean_naive_wape, 4),
        "mean_lgbm_wape": round(mean_lgbm_wape, 4),
        "wape_lift_pct": round(wape_lift_pct, 2),
        "mean_naive_cost_usd": round(mean_naive_cost, 2),
        "mean_lgbm_cost_usd": round(mean_lgbm_cost, 2),
        "cost_savings_usd": round(cost_savings_usd, 2),
        "cost_savings_pct": round(cost_savings_pct, 2),
    }
    metrics_path = docs_dir / "cv_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train demand forecasting model.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--mlflow-uri", type=str, default=DEFAULT_MLFLOW_URI)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    args = parser.parse_args()

    summary = train_and_evaluate(
        db_path=args.db_path,
        mlflow_uri=args.mlflow_uri,
        docs_dir=args.docs_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
