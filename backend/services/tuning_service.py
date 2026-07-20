"""
tuning_service.py — Lưu / đọc bộ tham số tối ưu (best_params.json) do
Optuna sinh ra trong `benchmark/tune_params.py`. Dùng chung bởi:

  - benchmark/tune_params.py               : ghi kết quả sau khi tuning
  - backend/services/benchmark_service.py  : trigger tuning, đọc để trả về UI
  - backend/routers/forecast.py            : đọc để dùng khi user chọn
                                              param_mode = "optimal"

File kết quả: benchmark/results/best_params.json

Cấu trúc:
{
  "lgbm": {
    "params":   {"n_estimators": 300, "learning_rate": 0.03, ...},
    "wrmsse":   0.8123,
    "n_trials": 40,
    "n_series": 10,
    "n_folds":  2,
    "tuned_at": "2026-07-18T10:00:00"
  },
  "arima": {
    "params": {},
    "wrmsse": null,
    "n_trials": 0,
    "note": "Không có tham số tunable ngoài horizon — dùng mặc định.",
    "tuned_at": "2026-07-18T10:00:00"
  },
  "legacy": { ... }
}
"""
import json
from pathlib import Path
from typing import Any, Optional

_BASE = Path(__file__).resolve().parent.parent.parent
BEST_PARAMS_PATH = _BASE / "benchmark" / "results" / "best_params.json"


def load_all_best_params() -> dict[str, Any]:
    """Đọc toàn bộ best_params.json. Trả về {} nếu chưa tune lần nào."""
    if not BEST_PARAMS_PATH.exists():
        return {}
    try:
        with open(BEST_PARAMS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def load_best_entry_for_model(model_id: str) -> Optional[dict[str, Any]]:
    """Trả về entry đầy đủ (params + metadata) cho 1 model, hoặc None."""
    return load_all_best_params().get(model_id)


def load_best_params_for_model(model_id: str) -> Optional[dict[str, Any]]:
    """Trả về CHỈ dict params tối ưu cho 1 model (để merge trực tiếp vào
    ForecastRequest.params), hoặc None nếu chưa tune / không có params."""
    entry = load_best_entry_for_model(model_id)
    if not entry:
        return None
    return entry.get("params") or None


def save_best_params(model_id: str, entry: dict[str, Any]) -> None:
    """Ghi/replace entry của 1 model vào best_params.json (giữ nguyên các
    model khác đã tune trước đó)."""
    BEST_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_params = load_all_best_params()
    all_params[model_id] = entry
    with open(BEST_PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_params, f, ensure_ascii=False, indent=2)