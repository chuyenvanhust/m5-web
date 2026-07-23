"""
Pydantic schemas cho request/response của API.
"""
from pydantic import BaseModel, Field
from typing import Any, Optional


# ── Request ───────────────────────────────────────────────────────────────────

class ForecastRequest(BaseModel):
    item_id:   str = Field(..., example="FOODS_1_001")
    store_id:  str = Field(..., example="CA_1")
    model_id:  str = Field(..., example="lgbm")
    train_end: str = Field(
        default="2016-03-01",
        description="Ngày kết thúc tập train (YYYY-MM-DD). "
                    "Data sau ngày này dùng để so sánh actual vs forecast."
    )
    params: dict[str, Any] = Field(
        default={},
        description="Hyperparameters cho model — lấy từ DEFAULT_PARAMS của model. "
                    "Với model 'lgbm', params bị bỏ qua vì luôn dùng model pretrained "
                    "(xem models/pretrained/README.md)."
    )


# ── Sub-schemas ───────────────────────────────────────────────────────────────

class DateValue(BaseModel):
    date:  str
    value: float


# ── Response ──────────────────────────────────────────────────────────────────

class ForecastResponse(BaseModel):
    item_id:  str
    store_id: str
    model_id: str
    model_name: str

    # Lịch sử 90 ngày gần nhất trước train_end (để vẽ context)
    history: list[dict]

    # Dự báo horizon ngày sau train_end
    forecast: list[dict]

    # Actual sau train_end nếu data tồn tại (để so sánh)
    actual: list[dict]

    # Metrics nếu có actual để tính (mae, rmse, rmsse, mape, wrmsse, revenue_weight_pct)
    metrics: dict[str, float] = {}

    # Feature importance (chỉ model có hỗ trợ, vd LightGBM) — xem
    # LgbmForecaster.get_feature_importance(). {} nếu model không hỗ trợ.
    # Cấu trúc: {"overall": [{feature, importance_pct, description}, ...],
    #            "by_bucket": {"1-7": [...], ...}}
    feature_importance: dict[str, Any] = {}

    # Chế độ tham số THỰC SỰ đã dùng — có thể khác param_mode được request nếu
    # optimal được yêu cầu nhưng model chưa tune (tự fallback về manual).
    param_mode_used: str = "manual"

    # Ghi chú khi có fallback (vd model chưa tune) — None nếu không có gì bất thường
    param_note: Optional[str] = None

    # Bộ params thực sự đưa vào model.fit() — để UI hiển thị minh bạch khi
    # dùng param_mode="optimal" (người dùng thấy được giá trị tối ưu là gì)
    params_used: dict[str, Any] = {}


class SeriesInfo(BaseModel):
    item_id:     str
    store_id:    str
    demand_type: str = ""
    mean_sales:  float = 0.0
    zero_ratio:  float = 0.0


class ModelInfo(BaseModel):
    id:          str
    name:        str
    description: str
    params:      dict[str, Any]