#backend\models\base.py
"""
BaseForecaster — abstract class cho tất cả models dự báo.

Để thêm model mới:
1. Tạo file <tên>_model.py trong thư mục models/
2. Kế thừa BaseForecaster
3. Set MODEL_ID, MODEL_NAME, DESCRIPTION, DEFAULT_PARAMS
4. Implement fit() và predict()
→ Registry tự discover, UI tự render form params.

Hỗ trợ profiling (CPU/RAM/thời gian) qua fit_with_profiling() —
dùng cho benchmark so sánh model (ARIMA vs LightGBM vs LSTM).
"""
from abc import ABC, abstractmethod
from typing import Any
import time
import os
import pandas as pd

import tracemalloc
import psutil


try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False


class BaseForecaster(ABC):

    # ── Metadata — bắt buộc override ─────────────────────────────────────────
    MODEL_ID:    str = ""
    MODEL_NAME:  str = ""
    DESCRIPTION: str = ""

    # ── Param schema — UI dùng để render form động ───────────────────────────
    DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
        "horizon": {
            "type": "int", "default": 14, "min": 1, "max": 56,
            "label": "Horizon (ngày)", "help": "Số ngày cần dự báo",
        }
    }

    # ── Abstract methods ──────────────────────────────────────────────────────

    @abstractmethod
    def fit(self, train: pd.DataFrame, params: dict[str, Any]) -> None:
        """
        Train model trên tập train.

        Parameters
        ----------
        train  : DataFrame từ DataService.get_series() — đã có đủ các cột
                 do m5-pipeline sinh ra (40 cột kể từ bản mở rộng feature:
                 lag/rolling/price/calendar/SNAP). Từng model chỉ dùng
                 tập con cột phù hợp (xem FEATURE_COLS / EXOG_COLS /
                 LSTM_FEATURES trong file model tương ứng).
        params : dict params từ user, đã merge với DEFAULT_PARAMS
        """

    @abstractmethod
    def predict(self, horizon: int) -> pd.DataFrame:
        """
        Dự báo horizon ngày tiếp theo sau ngày cuối của train.

        Returns
        -------
        DataFrame với 2 cột:
            date     : str "YYYY-MM-DD"
            forecast : float (số không âm)
        """

    # ── Helpers — có thể override ─────────────────────────────────────────────

    def get_param_schema(self) -> dict[str, dict[str, Any]]:
        """Trả về param schema để UI render. Override nếu schema dynamic."""
        return self.DEFAULT_PARAMS

    def merge_params(self, user_params: dict = None) -> dict:
        if user_params is None:
            user_params = {}
        merged = {k: v["default"] for k, v in self.DEFAULT_PARAMS.items()}
        merged.update(user_params)
        return merged

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Validate và coerce types cho params, clip về min/max."""
        validated = {}
        for key, meta in self.DEFAULT_PARAMS.items():
            value = params.get(key, meta["default"])
            ptype = meta.get("type", "float")

            if ptype == "int":
                value = int(value)
                if "min" in meta: value = max(meta["min"], value)
                if "max" in meta: value = min(meta["max"], value)
            elif ptype == "float":
                value = float(value)
                if "min" in meta: value = max(meta["min"], value)
                if "max" in meta: value = min(meta["max"], value)
            elif ptype == "bool":
                value = bool(value)
            elif ptype == "select":
                options = meta.get("options", [])
                if value not in options and options:
                    value = options[0]

            validated[key] = value
        return validated

    # ── Profiling — đo hiệu năng khi fit/predict ──────────────────────────────

    def fit_with_profiling(
        self, train: pd.DataFrame, params: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Wrapper quanh fit() — đo thời gian, CPU, và RAM đỉnh thực tế bằng tracemalloc.
        """
        if _PSUTIL_AVAILABLE:
            process = psutil.Process(os.getpid())
            cpu_before = process.cpu_times()
            mem_before = process.memory_info().rss / 1024**2
        else:
            cpu_before = mem_before = None

        # Khởi động công cụ bắt bộ nhớ đỉnh của Python
        tracemalloc.start()
        t0 = time.perf_counter()
        
        self.fit(train, params)
        
        elapsed = time.perf_counter() - t0
        # Trích xuất bộ nhớ đỉnh trong suốt quá trình fit() chạy
        _, peak_ram_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        profile = {"train_time_sec": round(elapsed, 4)}

        if _PSUTIL_AVAILABLE:
            cpu_after = process.cpu_times()
            mem_after = process.memory_info().rss / 1024**2
            profile.update({
                "cpu_user_sec":    round(cpu_after.user - cpu_before.user, 4),
                "cpu_system_sec":  round(cpu_after.system - cpu_before.system, 4),
                "memory_delta_mb": round(mem_after - mem_before, 2),
                "memory_peak_mb":  round(peak_ram_bytes / (1024**2), 2), # RAM đỉnh thực tế trong tiến trình
            })
        else:
            profile.update({
                "cpu_user_sec":    None,
                "cpu_system_sec":  None,
                "memory_delta_mb": None,
                "memory_peak_mb":  round(peak_ram_bytes / (1024**2), 2),
            })

        return profile

    def predict_with_profiling(self, horizon: int) -> tuple[pd.DataFrame, dict]:
        """
        Wrapper quanh predict() — đo thời gian predict riêng biệt với fit.
        Một số model (LSTM) có inference time đáng kể cần đo riêng.
        """
        t0 = time.perf_counter()
        result = self.predict(horizon)
        elapsed = time.perf_counter() - t0
        return result, {"predict_time_sec": round(elapsed, 4)}