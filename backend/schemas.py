"""
Pydantic schemas cho request/response của API.
"""
from pydantic import BaseModel, Field
from typing import Any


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
        description="Hyperparameters cho model — lấy từ DEFAULT_PARAMS của model"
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

    # Metrics nếu có actual để tính
    metrics: dict[str, float] = {}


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
