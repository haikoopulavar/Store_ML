"""API integration tests for FastAPI /health and /predict endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app


def test_health_and_predict_endpoints() -> None:
    payload = {
        "store_id": 1,
        "on_promotion": 1,
        "is_open": 1,
        "is_state_holiday": 0,
        "is_school_holiday": 1,
        "store_type": "c",
        "assortment": "a",
        "competition_distance": 1270.0,
        "has_promo2": 0,
        "day_of_week": 5,
        "month_of_year": 7,
        "is_payday_window": 0,
        "sales_lag_35": 4800.0,
        "sales_lag_42": 4500.0,
        "rolling_mean_7d_lag35": 4200.0,
        "rolling_mean_28d_lag35": 4300.0,
        "rolling_std_28d_lag35": 650.0,
        "promo_days_last_14d_lag35": 5.0,
    }

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["model_name"] == "store_demand_forecaster"

        pred_resp = client.post("/predict", json=payload)
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()
        assert pred_data["store_id"] == 1
        assert pred_data["predicted_sales"] > 0.0

        closed_payload = {**payload, "is_open": 0}
        closed_resp = client.post("/predict", json=closed_payload)
        assert closed_resp.status_code == 200
        assert closed_resp.json()["predicted_sales"] == 0.0
