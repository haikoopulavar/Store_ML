# Multi-Store Demand & Inventory Forecasting (End-to-End MLOps)

An end-to-end, point-in-time safe demand forecasting and inventory cost optimization pipeline across **1,115 Rossmann retail stores** (`1,017,209` daily records). Built with **DuckDB**, **dbt**, **LightGBM (Tweedie)**, **MLflow**, **SHAP**, **FastAPI**, **Streamlit**, and **Docker**.

---

## Business Framing: Asymmetric Inventory Error Costs

Standard symmetric metrics like RMSE or MAE assume over-forecasting and under-forecasting carry equal business risk. In retail replenishment, errors are strongly asymmetric:

- **Under-prediction (Stockout):** Lost gross margin and customer churn — penalized at **`$5.00 / unit`**.
- **Over-prediction (Overstock):** Capital tie-up, storage, and spoilage — penalized at **`$1.50 / unit`**.

$$\text{Inventory Cost} = \sum_{t} \Big( 1.50 \cdot \max(0, \hat{y}_t - y_t) + 5.00 \cdot \max(0, y_t - \hat{y}_t) \Big)$$

We evaluate models on both **WAPE** (Weighted Absolute Percentage Error, robust to zero-sales Sundays) and **Asymmetric Inventory Cost ($)** across 3 expanding-window temporal folds.

---

## Architecture

```mermaid
flowchart LR
    A["Raw CSVs<br/>(train.csv, store.csv)"] -->|"src/data/ingest.py"| B[("DuckDB<br/>raw.train & raw.store")]
    B -->|"dbt_features<br/>(35-day lag buffer)"| C[("DuckDB<br/>marts.fct_store_features")]
    C -->|"pytest<br/>test_no_leakage.py"| D{"Perturbation<br/>Leakage Audit"}
    C -->|"src/models/train.py<br/>3-Fold Expanding CV"| E["LightGBM Tweedie<br/>+ SHAP Explainer"]
    E -->|"mlflow.db"| F[("MLflow Model Registry<br/>store_demand_forecaster")]
    F -->|"src/api/main.py"| G["FastAPI Service<br/>/predict & /health"]
    F -->|"app/dashboard.py"| H["Streamlit Simulator<br/>Hold/Stockout Sliders"]
    C --> H
```

---

## Leak-Free SQL Feature Mart (35-Day Buffer)

Forecasting a **28-day replenishment horizon** with a **7-day reporting/ingestion delay** means target values from the most recent **35 days** are unavailable at inference time. Every lag and rolling window in `dbt_features/models/marts/fct_store_features.sql` is strictly offset by at least 35 rows per `store_id`:

- `sales_lag_35`, `sales_lag_42`
- `rolling_mean_7d_lag35` (`ROWS BETWEEN 41 PRECEDING AND 35 PRECEDING`)
- `rolling_mean_28d_lag35`, `rolling_std_28d_lag35` (`ROWS BETWEEN 62 PRECEDING AND 35 PRECEDING`)
- `promo_days_last_14d_lag35` (`ROWS BETWEEN 48 PRECEDING AND 35 PRECEDING`)
- Cyclical calendar encodings (`dow_sin`, `dow_cos`, `is_payday_window`) and store metadata (`store_type`, `assortment`, `competition_distance`, `has_promo2`).

Automated perturbation invariance tests (`tests/test_no_leakage.py`) verify that injecting an artificial `999,999` sales spike on `spike_date` leaves all engineered features completely unchanged prior to `spike_date + 35 days` and isolates partitions across stores.

---

## Benchmark Results (3-Fold Expanding-Window CV)

Each fold trains on expanding historical data, skips a **7-day gap**, and evaluates on a **28-day holdout window** across all 1,115 stores (`31,220` store-days per fold), logged to `sqlite:///mlflow.db` under experiment `rossmann_demand_forecasting`.

| Fold | Validation Window | Train Rows | Seasonal Naive (35d) WAPE | LightGBM Tweedie WAPE | Seasonal Naive Cost ($) | LightGBM Tweedie Cost ($) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `2015-05-09` to `2015-06-05` | 868,914 | 32.90% | **10.08%** | \$197,371,319.50 | **\$70,819,254.58** |
| 2 | `2015-06-06` to `2015-07-03` | 900,134 | 35.33% | **9.28%** | \$229,954,176.50 | **\$49,596,017.96** |
| 3 | `2015-07-04` to `2015-07-31` | 931,354 | 33.66% | **9.67%** | \$206,281,008.50 | **\$60,016,460.66** |
| **Mean** | **3 × 28-day folds** | — | **33.96%** | **9.68%** | **\$211,202,168.17** | **\$60,143,911.07** |

- **Relative WAPE Reduction:** **71.51%** (`33.96%` → `9.68%`)
- **Simulated Asymmetric Cost Savings:** **\$151,058,257.10** per 28-day cycle (**71.52%** cost reduction)

---

## Model Explainability & Holdout Forecast

### SHAP Global Feature Attribution

![SHAP Summary Plot](docs/shap_summary.png)

### Store 1 — 28-Day Holdout Forecast vs. Actual Sales

![Store 1 Forecast Plot](docs/store1_forecast.png)

---

## Project Structure

```text
├── app/
│   └── dashboard.py            # Interactive Streamlit inventory cost simulator
├── data/raw/                   # Rossmann CSVs (train.csv, store.csv)
├── dbt_features/
│   ├── dbt_project.yml
│   ├── profiles.yml            # Local DuckDB target (../data/warehouse.duckdb)
│   ├── macros/generate_schema_name.sql
│   └── models/
│       ├── staging/stg_daily_sales.sql
│       └── marts/fct_store_features.sql
├── docs/
│   ├── cv_metrics.json
│   ├── shap_summary.png
│   └── store1_forecast.png
├── src/
│   ├── data/ingest.py          # Raw CSV -> DuckDB schema `raw`
│   ├── models/features.py      # Shared feature schema, categories, WAPE & cost metrics
│   ├── models/train.py         # Expanding-window CV, MLflow tracking & SHAP plots
│   └── api/main.py             # FastAPI /predict and /health endpoints
├── tests/
│   ├── test_no_leakage.py      # 35-day perturbation invariance & mart integrity tests
│   └── test_api.py             # FastAPI endpoint integration tests
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Setup & Execution

### 1. Environment Setup

```bash
uv venv --python 3.12 .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:       source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Data Ingestion & dbt Feature Mart

```bash
python -m src.data.ingest

cd dbt_features
dbt run --profiles-dir . --no-send-anonymous-usage-stats
dbt test --profiles-dir . --no-send-anonymous-usage-stats
cd ..
```

### 3. Run Leakage & API Verification Tests

```bash
pytest -v
ruff check src tests app
```

### 4. Train, Log to MLflow & Generate SHAP Plots

```bash
python -m src.models.train
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### 5. Launch FastAPI & Streamlit Simulator

```bash
# Terminal 1: FastAPI Inference Service
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Streamlit Inventory Cost Simulator
streamlit run app/dashboard.py --server.port 8501
```

Example `/predict` request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "store_id": 1,
    "on_promotion": 1,
    "is_open": 1,
    "store_type": "c",
    "assortment": "a",
    "competition_distance": 1270.0,
    "day_of_week": 5,
    "month_of_year": 7,
    "sales_lag_35": 4800.0,
    "sales_lag_42": 4500.0,
    "rolling_mean_7d_lag35": 4200.0,
    "rolling_mean_28d_lag35": 4300.0,
    "rolling_std_28d_lag35": 650.0,
    "promo_days_last_14d_lag35": 5.0
  }'
```

### 6. Docker

```bash
docker build -t demand-forecasting-mlops .

# Run FastAPI (mount local mlflow.db)
docker run --rm -p 8000:8000 -v ${PWD}/mlflow.db:/app/mlflow.db demand-forecasting-mlops

# Run Streamlit Simulator (mount local data & mlflow.db)
docker run --rm -p 8501:8501 -v ${PWD}/data:/app/data -v ${PWD}/mlflow.db:/app/mlflow.db \
  demand-forecasting-mlops streamlit run app/dashboard.py --server.port 8501 --server.address 0.0.0.0
```
