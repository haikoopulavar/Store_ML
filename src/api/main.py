"""FastAPI inference service for multi-store demand forecasting."""

from __future__ import annotations

import logging
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import mlflow.lightgbm
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, Field

from src.models.features import prepare_features

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MLFLOW_URI = f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
MODEL_NAME = "store_demand_forecaster"
DEFAULT_MODEL_URI = f"models:/{MODEL_NAME}/latest"


class ForecastRequest(BaseModel):
    """Input feature payload for single-store daily demand prediction."""

    store_id: int = Field(..., ge=1, le=1115)
    on_promotion: int = Field(0, ge=0, le=1)
    is_open: int = Field(1, ge=0, le=1)
    is_state_holiday: int = Field(0, ge=0, le=1)
    is_school_holiday: int = Field(0, ge=0, le=1)
    store_type: Literal["a", "b", "c", "d"] = "a"
    assortment: Literal["a", "b", "c"] = "a"
    competition_distance: float = Field(500.0, ge=-1.0)
    has_promo2: int = Field(0, ge=0, le=1)
    day_of_week: int = Field(..., ge=0, le=6)
    month_of_year: int = Field(..., ge=1, le=12)
    dow_sin: float | None = None
    dow_cos: float | None = None
    is_payday_window: int = Field(0, ge=0, le=1)
    sales_lag_35: float = Field(..., ge=0.0)
    sales_lag_42: float = Field(..., ge=0.0)
    rolling_mean_7d_lag35: float = Field(..., ge=0.0)
    rolling_mean_28d_lag35: float = Field(..., ge=0.0)
    rolling_std_28d_lag35: float = Field(0.0, ge=0.0)
    promo_days_last_14d_lag35: float = Field(0.0, ge=0.0)


class ForecastResponse(BaseModel):
    """Predicted daily demand for a store."""

    store_id: int
    predicted_sales: float
    model_name: str
    model_uri: str


class HealthResponse(BaseModel):
    """Service health and model readiness payload."""

    status: str
    model_loaded: bool
    model_name: str
    model_uri: str


def load_registered_model() -> Any:
    """Load the latest registered LightGBM forecaster from MLflow."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_URI)
    model_uri = os.getenv("MODEL_URI", DEFAULT_MODEL_URI)
    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.lightgbm.load_model(model_uri)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load the MLflow registered model once at startup."""
    if not hasattr(application.state, "model") or application.state.model is None:
        try:
            application.state.model = load_registered_model()
        except (MlflowException, OSError, RuntimeError) as exc:
            logger.warning("Could not load MLflow model at startup: %s", exc)
            application.state.model = None
    yield


app = FastAPI(
    title="Multi-Store Demand Forecasting API",
    version="1.0.0",
    description="Point-in-time safe LightGBM Tweedie demand forecasting service.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service liveness and MLflow model readiness."""
    model = getattr(app.state, "model", None)
    model_uri = os.getenv("MODEL_URI", DEFAULT_MODEL_URI)
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        model_name=MODEL_NAME,
        model_uri=model_uri,
    )


@app.post("/predict", response_model=ForecastResponse)
def predict(request: ForecastRequest) -> ForecastResponse:
    """Generate a single-store daily demand forecast."""
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Registered model is not loaded. Run training first or check MLFLOW_TRACKING_URI.",
        )

    payload = request.model_dump()
    if payload["dow_sin"] is None:
        payload["dow_sin"] = math.sin(2.0 * math.pi * payload["day_of_week"] / 7.0)
    if payload["dow_cos"] is None:
        payload["dow_cos"] = math.cos(2.0 * math.pi * payload["day_of_week"] / 7.0)

    features = prepare_features(pd.DataFrame([payload]))
    raw_pred = float(np.clip(model.predict(features)[0], 0.0, None))
    if request.is_open == 0:
        raw_pred = 0.0

    return ForecastResponse(
        store_id=request.store_id,
        predicted_sales=round(raw_pred, 2),
        model_name=MODEL_NAME,
        model_uri=os.getenv("MODEL_URI", DEFAULT_MODEL_URI),
    )
