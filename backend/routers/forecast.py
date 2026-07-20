"""
Router: /api/forecast — chạy model và trả kết quả dự báo.

Thay đổi so với bản trước:
  - Metrics (mae/rmse/rmsse/mape) chuyển sang dùng chung
    backend/services/metrics_service.py (trước đây có 1 bản `_compute_metrics`
    riêng ở đây, dễ lệch với benchmark). Thêm WRMSSE + revenue_weight_pct.
  - Thêm 2 chế độ chọn tham số qua `req.param_mode`:
      "manual"  : dùng đúng params người dùng tự chỉnh trong UI (như cũ).
      "optimal" : dùng bộ tham số tối ưu do Optuna tìm ra ở trang Benchmark
                  (benchmark/tune_params.py → benchmark/results/best_params.json).
                  Nếu model chưa được tune, tự fallback về manual và trả
                  `param_note` giải thích cho UI hiển thị.
"""
import pandas as pd
from fastapi import APIRouter, HTTPException
from ..schemas import ForecastRequest, ForecastResponse
from ..models.registry import get_model, list_models
from ..services.data_service import get_data_service
from ..services import metrics_service
from ..services.tuning_service import load_best_entry_for_model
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
    3. Xác định params thực sự dùng (manual hoặc optimal — xem docstring module)
    4. fit() model
    5. predict() horizon ngày
    6. Nếu có actual sau train_end → tính metrics (mae/rmse/rmsse/mape/wrmsse)
    7. Trả về history (180 ngày), forecast, actual, metrics, params_used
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

    # ── Xác định params thực sự dùng: manual vs optimal ─────────────────────────
    final_params = req.params.copy()
    param_mode_used = req.param_mode
    param_note = None

    if req.param_mode == "optimal":
        entry = load_best_entry_for_model(req.model_id)

        if entry and entry.get("mode") == "per_bucket":
            # LightGBM (direct-like) — mỗi bucket horizon (near/mid/far) có
            # bộ tham số RIÊNG do tune_model_bucketed() tìm ra (xem
            # benchmark/tune_params.py). Gộp vào params["bucket_overrides"]
            # để LgbmForecaster.fit() áp dụng đúng cho từng bucket.
            bucket_overrides = {
                label: info["params"]
                for label, info in entry.get("bucket_overrides", {}).items()
                if info.get("params")
            }
            if bucket_overrides:
                final_params = {"bucket_overrides": bucket_overrides}
                if "horizon" in req.params:
                    final_params["horizon"] = req.params["horizon"]
                # Giữ lại các lựa chọn thủ công khác của user không thuộc
                # phạm vi tune riêng bucket (vd auto_min_child_samples)
                for k, v in req.params.items():
                    final_params.setdefault(k, v)
            else:
                param_mode_used = "manual"
                param_note = (
                    f"Model '{req.model_id}' đã tune nhưng KHÔNG bucket nào có "
                    "kết quả hợp lệ. Đang dùng tham số tự chỉnh / mặc định."
                )

        elif entry and entry.get("params"):
            # ARIMA/LSTM (không có bucket) — 1 bộ tham số dùng chung, như cũ.
            # best_params.json KHÔNG chứa 'horizon' (tune_params.py loại trừ
            # nó khỏi không gian tìm kiếm) — giữ lại horizon user đã chọn.
            final_params = dict(entry["params"])
            if "horizon" in req.params:
                final_params["horizon"] = req.params["horizon"]

        else:
            param_mode_used = "manual"
            param_note = (
                f"Chưa có tham số tối ưu cho model '{req.model_id}'. "
                "Hãy chạy Optuna tuning ở trang Benchmark (POST /api/benchmark/tune) trước. "
                "Đang dùng tham số tự chỉnh / mặc định."
            )

    # ── Fit & Predict ──────────────────────────────────────────────────────────
    horizon = final_params.get("horizon", 14)
    
    try:
        if req.model_id == "lgbm":
            # v6: Load-and-Predict cho LightGBM (dự báo tức thì)
            if not LgbmForecaster.has_pretrained(req.store_id):
                raise ValueError(
                    f"Chưa có Store-Level pretrained model cho store '{req.store_id}'. "
                    f"Vui lòng chạy offline training trước."
                )
            
            model = LgbmForecaster.load_pretrained(req.store_id)
            model._full_df = full_df # vẫn cần calendar/price lookup
            forecast_df = model.predict_series(req.item_id, train_df, horizon)
            
            param_mode_used = "pretrained"
            param_note = (
                f"Sử dụng Store-Level Global model (pretrained offline). "
                f"Dự báo tức thì bằng {model.MODEL_NAME}."
            )
        else:
            # Các model khác (ARIMA, LSTM): Fit mới mỗi request (Local mode)
            model._full_df = full_df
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

        # WRMSSE (xấp xỉ Level-12, xem metrics_service.weighted_rmsse) — với
        # đúng 1 series, giá trị chuẩn hoá sẽ TRÙNG với RMSSE (trọng số chỉ có
        # ý nghĩa phân biệt khi so sánh NHIỀU series cùng lúc, xem trang
        # Benchmark). Vẫn hiển thị để người dùng thấy tỷ trọng doanh thu của
        # series này trong toàn bộ dataset.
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
            feature_importance = {}   # không để lỗi phụ này làm hỏng cả response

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