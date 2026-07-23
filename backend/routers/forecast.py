"""
Router: /api/forecast — chạy model và trả kết quả dự báo.

=== Thay đổi (bỏ phần tune/train online) ===
- KHÔNG còn `param_mode="optimal"` (từng đọc benchmark/results/best_params.json
  do Optuna sinh ra) — toàn bộ pipeline tuning đã bị gỡ khỏi app. Params luôn
  là params người dùng tự chỉnh trong UI (param_mode cố định "manual").
- LightGBM (`model_id="lgbm"`) LUÔN dùng model pretrained nạp từ
  `models/pretrained/` (xem `LgbmForecaster.load_pretrained`) — không còn
  nhánh fallback tự train. Nếu store chưa có pretrained model, trả lỗi rõ
  ràng hướng dẫn xem `models/pretrained/README.md`.
- ARIMA vẫn tự fit() mỗi request như cũ (không cần pretrained).
"""
import pandas as pd
from fastapi import APIRouter, HTTPException
from ..schemas import ForecastRequest, ForecastResponse
from ..models.registry import get_model, list_models
from ..services.data_service import get_data_service
from ..services import metrics_service
from ..models.lgbm_model import LgbmForecaster

router = APIRouter(prefix="/api/forecast", tags=["forecast"])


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
    3. model_id == "lgbm"  → load pretrained (models/pretrained/), predict tức thì
       model_id khác (arima) → fit() ngay trên train_df rồi predict()
    4. Nếu có actual sau train_end → tính metrics (mae/rmse/rmsse/mape/wrmsse)
    5. Trả về history (180 ngày), forecast, actual, metrics
    """
    svc = get_data_service()

    # ── Load data ──────────────────────────────────────────────────────────────
    # Load full series (bao gồm cả ngày tương lai trong parquet) để model tra cứu
    # is_holiday, snap, sell_price cho các ngày forecast — tránh hard-code 0.
    full_df = svc.get_series(req.item_id, req.store_id)
    train_df = full_df[full_df["date"] <= pd.Timestamp(req.train_end)].copy()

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

    final_params = req.params.copy()
    param_mode_used = "manual"
    param_note = None
    horizon = final_params.get("horizon", 14)

    try:
        if req.model_id == "lgbm":
            model = LgbmForecaster.load_pretrained(req.store_id)
            horizon = final_params.get("horizon", 28)
            forecast_mode = final_params.get("forecast_mode", "csv")
            fusion_type = final_params.get("fusion_type", "fusion")
            
            # For forecast page, we only predict private period (d_1942 to d_1969)
            # So start_date is 2016-05-23
            start_date = "2016-05-23"
            
            # Predict
            forecast_df = model.predict_series(
                req.item_id, req.store_id, horizon, 
                param_mode=forecast_mode, fusion_type=fusion_type, start_date=start_date
            )

            param_mode_used = forecast_mode
            param_note = "Kaggle Fusion inference" if forecast_mode == "inference" else "CSV Lookup from Kaggle Submission"
        else:
            # ARIMA: fit mới mỗi request
            model._full_df = full_df
            # For ARIMA, we still use the UI's train_end (or default to validation end)
            model.fit(train_df, final_params.copy())
            forecast_df = model.predict(horizon)

    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(500, f"Lỗi khi train/predict: {e}")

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

    # ── Metrics (mae/rmse/rmsse/mape + wrmsse) ──────────────────────────────────
    metrics = {}
    if actual_records:
        actual_vals   = [r["actual"]   for r in actual_records]
        forecast_vals = [r["forecast"] for r in forecast_df.to_dict("records")]
        train_sales   = train_df["sales"].fillna(0).tolist()
        metrics = metrics_service.compute_point_metrics(
            actual_vals, forecast_vals, train_series=train_sales
        )

        if metrics.get("rmsse") is not None:
            key = (req.item_id, req.store_id)
            weights = svc.get_series_weights_batch([key], req.train_end)
            weight = weights.get(key, 0.0)
            wrmsse = metrics_service.weighted_rmsse({key: metrics["rmsse"]}, {key: weight})
            if wrmsse is not None:
                metrics["wrmsse"] = wrmsse
            metrics["revenue_weight_pct"] = round(weight * 100, 4)

    # ── History (180 ngày context) ──────────────────────────────────────────────
    history_records = (
        train_df.tail(180)[["date", "sales"]]
        .assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"))
        .to_dict("records")
    )

    # ── Feature importance (chỉ model có hỗ trợ, vd LightGBM) ───────────────────
    feature_importance = {}
    if hasattr(model, "get_feature_importance"):
        try:
            feature_importance = model.get_feature_importance(top_n=15)
        except Exception:
            feature_importance = {}

    return ForecastResponse(
        item_id    = req.item_id,
        store_id   = req.store_id,
        model_id   = req.model_id,
        model_name = model.MODEL_NAME,
        history    = history_records,
        forecast   = forecast_df.to_dict("records"),
        actual     = actual_records,
        metrics    = metrics,
        feature_importance = feature_importance,
        param_mode_used = param_mode_used,
        param_note      = param_note,
        params_used     = final_params,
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
