"""
LightGBM Forecaster — model đầu tiên, phù hợp nhất với M5.
Dùng recursive forecast: prediction ngày t được dùng làm
lag/rolling input cho ngày t+1.
"""
import pandas as pd
import numpy as np
from typing import Any
from .base import BaseForecaster

try:
    import lightgbm as lgb
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False


FEATURE_COLS = [
    "day_of_week", "month", "is_holiday", "is_weekend",
    "snap", "sell_price", "rolling_7", "rolling_28",
    "lag_7", "lag_14", "lag_28",
]


class LgbmForecaster(BaseForecaster):

    MODEL_ID    = "lgbm"
    MODEL_NAME  = "LightGBM"
    DESCRIPTION = (
        "Gradient Boosting Tree — nhanh, ổn định, phù hợp với M5. "
        "Dùng recursive forecast với lag/rolling features."
    )

    DEFAULT_PARAMS = {
        "horizon": {
            "type": "int", "default": 14, "min": 1, "max": 56,
            "label": "Horizon (ngày)", "help": "Số ngày cần dự báo",
        },
        "n_estimators": {
            "type": "int", "default": 200, "min": 50, "max": 2000,
            "label": "Số cây (n_estimators)",
            "help": "Số lượng cây boosting. Nhiều hơn = chính xác hơn nhưng chậm hơn",
        },
        "learning_rate": {
            "type": "float", "default": 0.05, "min": 0.001, "max": 0.5,
            "step": 0.001,
            "label": "Learning rate",
            "help": "Tốc độ học. Nhỏ hơn = cần nhiều cây hơn",
        },
        "num_leaves": {
            "type": "int", "default": 31, "min": 4, "max": 256,
            "label": "Số lá (num_leaves)",
            "help": "Độ phức tạp của mỗi cây. Cao hơn dễ overfit",
        },
        "max_depth": {
            "type": "int", "default": -1, "min": -1, "max": 20,
            "label": "Max depth (-1 = không giới hạn)",
            "help": "-1 để không giới hạn độ sâu",
        },
        "min_child_samples": {
            "type": "int", "default": 20, "min": 1, "max": 200,
            "label": "Min samples per leaf",
            "help": "Số mẫu tối thiểu trong mỗi lá — giúp chống overfit",
        },
        "subsample": {
            "type": "float", "default": 0.8, "min": 0.1, "max": 1.0,
            "step": 0.05,
            "label": "Row subsample",
            "help": "Tỷ lệ rows dùng cho mỗi cây",
        },
        "colsample_bytree": {
            "type": "float", "default": 0.8, "min": 0.1, "max": 1.0,
            "step": 0.05,
            "label": "Feature subsample",
            "help": "Tỷ lệ features dùng cho mỗi cây",
        },
    }

    def __init__(self):
        if not _LGBM_AVAILABLE:
            raise ImportError(
                "LightGBM chưa được cài đặt. "
                "Chạy: pip install lightgbm"
            )
        self._model = None
        self._train: pd.DataFrame = pd.DataFrame()
        self._last_date: pd.Timestamp = None
        self._horizon: int = 14

    def fit(self, train: pd.DataFrame, params: dict[str, Any]) -> None:
        params = self.merge_params(params)
        params = self.validate_params(params)

        self._horizon  = params.pop("horizon", 14)
        self._last_date = train["date"].max()
        self._train     = train.sort_values("date").copy()

        X = train[FEATURE_COLS].fillna(0).astype("float32")
        y = train["sales"].fillna(0).astype("float32")

        self._model = lgb.LGBMRegressor(
            n_estimators       = params["n_estimators"],
            learning_rate      = params["learning_rate"],
            num_leaves         = params["num_leaves"],
            max_depth          = params["max_depth"],
            min_child_samples  = params["min_child_samples"],
            subsample          = params["subsample"],
            colsample_bytree   = params["colsample_bytree"],
            random_state       = 42,
            verbose            = -1,
            n_jobs             = -1,
        )
        self._model.fit(X, y)

    def predict(self, horizon: int) -> pd.DataFrame:
        if self._model is None:
            raise RuntimeError("Model chưa được train. Gọi fit() trước.")

        history = self._train.sort_values("date").copy()
        results = []

        for i in range(horizon):
            next_date = self._last_date + pd.Timedelta(days=i + 1)
            row_dict  = self._build_future_row(history, next_date)

            X    = pd.DataFrame([row_dict])[FEATURE_COLS].fillna(0).astype("float32")
            pred = float(self._model.predict(X)[0])
            pred = max(0.0, round(pred, 1))

            # Thêm prediction vào history để tính lag cho bước tiếp theo
            new_row = pd.DataFrame([{
                "date":        next_date,
                "sales":       pred,
                "sell_price":  row_dict["sell_price"],
                "day_of_week": row_dict["day_of_week"],
                "month":       row_dict["month"],
                "is_holiday":  row_dict["is_holiday"],
                "is_weekend":  row_dict["is_weekend"],
                "snap":        row_dict["snap"],
                "rolling_7":   row_dict["rolling_7"],
                "rolling_28":  row_dict["rolling_28"],
                "lag_7":       row_dict["lag_7"],
                "lag_14":      row_dict["lag_14"],
                "lag_28":      row_dict["lag_28"],
            }])
            history = pd.concat([history, new_row], ignore_index=True)

            results.append({
                "date":     next_date.strftime("%Y-%m-%d"),
                "forecast": pred,
            })

        return pd.DataFrame(results)

    def _build_future_row(
        self, history: pd.DataFrame, next_date: pd.Timestamp
    ) -> dict:
        sales_arr = history["sales"].fillna(0).values

        # Lag features — lấy từ lịch sử đã bao gồm predictions trước
        def safe_lag(arr, n):
            return float(arr[-n]) if len(arr) >= n else 0.0

        def safe_roll(arr, n):
            return float(np.mean(arr[-n:])) if len(arr) >= n else float(np.mean(arr))

        return {
            "day_of_week": int(next_date.weekday()),
            "month":       int(next_date.month),
            "is_weekend":  int(next_date.weekday() >= 5),
            "is_holiday":  0,   # conservative — không biết holiday tương lai
            "snap":        0,
            "sell_price":  float(history["sell_price"].iloc[-1]),
            "lag_7":       safe_lag(sales_arr, 7),
            "lag_14":      safe_lag(sales_arr, 14),
            "lag_28":      safe_lag(sales_arr, 28),
            "rolling_7":   safe_roll(sales_arr, 7),
            "rolling_28":  safe_roll(sales_arr, 28),
        }
