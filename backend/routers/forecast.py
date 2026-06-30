"""
Router: /api/forecast — chạy model và trả kết quả dự báo.
"""
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from ..schemas import ForecastRequest, ForecastResponse
from ..models.registry import get_model, list_models
from ..services.data_service import get_data_service

router = APIRouter(prefix="/api/forecast", tags=["forecast"])


# ── Helpers ───────────────────────────────────────────────────────────────────

def _compute_metrics(actual: list[float], forecast: list[float]) -> dict:
    """
    Tính MAE, RMSE, MAPE nếu có đủ actual để so sánh.
    Chỉ tính trên các ngày có actual > 0 để tránh division by zero.
    """
    if not actual or not forecast:
        return {}

    n = min(len(actual), len(forecast))
    a = np.array(actual[:n], dtype=float)
    f = np.array(forecast[:n], dtype=float)

    mae  = float(np.mean(np.abs(a - f)))
    rmse = float(np.sqrt(np.mean((a - f) ** 2)))

    # MAPE chỉ tính trên actual > 0
    nonzero = a > 0
    mape = (
        float(np.mean(np.abs((a[nonzero] - f[nonzero]) / a[nonzero])) * 100)
        if nonzero.any() else None
    )

    metrics = {"mae": round(mae, 4), "rmse": round(rmse, 4)}
    if mape is not None:
        metrics["mape"] = round(mape, 2)
    return metrics


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/models")
def get_available_models():
    """
    Trả về danh sách tất cả models đã đăng ký trong registry.
    UI dùng để render ModelSelector và ParamPanel.
    """
    return {"models": list_models()}


@router.post("/run", response_model=ForecastResponse)
def run_forecast(req: ForecastRequest):
    """
    Chạy forecast cho 1 series với model và params được chọn.

    Flow:
    1. Load series từ DataService
    2. Split train / test theo train_end
    3. fit() model
    4. predict() horizon ngày
    5. Nếu có actual sau train_end → tính metrics
    6. Trả về history (90 ngày), forecast, actual, metrics
    """
    svc = get_data_service()

    # ── Load data ──────────────────────────────────────────────────────────────
    train_df = svc.get_series(
        req.item_id, req.store_id, end_date=req.train_end
    )
    if train_df.empty:
        raise HTTPException(
            404,
            f"Không tìm thấy series: {req.item_id} / {req.store_id}"
        )

    # ── Init model ─────────────────────────────────────────────────────────────
    try:
        model = get_model(req.model_id)
    except ValueError as e:
        raise HTTPException(400, str(e))

    # ── Fit ────────────────────────────────────────────────────────────────────
    try:
        model.fit(train_df, req.params.copy())
    except Exception as e:
        raise HTTPException(500, f"Lỗi khi train model: {e}")

    # ── Predict ────────────────────────────────────────────────────────────────
    horizon = req.params.get("horizon", 14)
    try:
        forecast_df = model.predict(horizon)
    except Exception as e:
        raise HTTPException(500, f"Lỗi khi predict: {e}")

    # ── Actual (nếu có) ────────────────────────────────────────────────────────
    actual_df = svc.get_series(
        req.item_id, req.store_id, start_date=req.train_end
    )
    actual_records = []
    if not actual_df.empty:
        actual_records = (
            actual_df.head(horizon)[["date", "sales"]]
            .assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"))
            .rename(columns={"sales": "actual"})
            .to_dict("records")
        )

    # ── Metrics ────────────────────────────────────────────────────────────────
    metrics = {}
    if actual_records:
        actual_vals   = [r["actual"]   for r in actual_records]
        forecast_vals = [r["forecast"] for r in forecast_df.to_dict("records")]
        metrics = _compute_metrics(actual_vals, forecast_vals)

    # ── History (180 ngày context) ──────────────────────────────────────────────
    history_records = (
        train_df.tail(180)[["date", "sales"]]
        .assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"))
        .to_dict("records")
    )

    return ForecastResponse(
        item_id    = req.item_id,
        store_id   = req.store_id,
        model_id   = req.model_id,
        model_name = model.MODEL_NAME,
        history    = history_records,
        forecast   = forecast_df.to_dict("records"),
        actual     = actual_records,
        metrics    = metrics,
    )


@router.get("/params/{model_id}")
def get_model_params(model_id: str):
    """
    Trả về param schema của 1 model cụ thể.
    UI dùng để re-render ParamPanel khi đổi model.
    """
    try:
        model = get_model(model_id)
        return {
            "model_id": model_id,
            "params":   model.get_param_schema(),
        }
    except ValueError as e:
        raise HTTPException(404, str(e))
