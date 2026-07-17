"""
LightGBM Forecaster — model đầu tiên, phù hợp nhất với M5.
Dùng recursive forecast: prediction ngày t được dùng làm
lag/rolling input cho ngày t+1.

=== Lịch sử thay đổi & lý do (đọc trước khi sửa tiếp) ===

v1 (baseline): 11 feature cơ bản (lag_7/14/28, rolling_7/28, calendar).

v2 ("cải tiến" trước đây, ĐÃ GỠ BỎ): dùng exponential-weighted rolling
riêng trong `_build_future_row()` (alpha=0.5, sau đó có người chỉnh
alpha=1.0) + threshold ép về 0 khi pred < 1.0 + tweedie_variance_power
tăng dần. Vấn đề: exponential rolling trong lúc PREDICT không khớp với
rolling MEAN thường (không trọng số) dùng lúc TRAIN trong pipeline
(`price_lag_features.py`). Mismatch train/serving feature này khiến
model học một phân phối nhưng lúc suy luận lại nhận input theo phân
phối khác.

v3: pipeline mở rộng lên 36 feature + `_build_future_row()` viết lại
để tái tạo CHÍNH XÁC từng feature y hệt logic pipeline (không exponential
weighting). Cải tiến so với v3:

v4 (hiện tại):
  - Bỏ `min(params["min_child_samples"], 3)` — UI bị bypass hoàn toàn,
    user set 20 nhưng luôn train với 3. Nay dùng đúng giá trị người dùng.
  - Thêm `tweedie_variance_power` làm tham số tunable trong UI (default
    1.2). Trước đây hardcode 1.1, user không thể thực nghiệm.
  - Lưu raw float (không làm tròn) vào history khi recursive. `round(pred)`
    trước đây trong vòng lặp gây mất thông tin: model dự báo 0.6 → lưu 1,
    model dự báo 0.49 → lưu 0. Kết quả lag_1/lag_2 trong bước tiếp theo
    bị nhiễu loạn 0/1 thay vì giá trị liên tục. Nay chỉ làm tròn ở OUTPUT
    cuối cùng, không phải trong history.
  - Default num_leaves 31 → 63, min_child_samples 20 → 5. Lý do: với 36
    feature và dữ liệu retail có nhiều pattern phức tạp (spike/holiday/SNAP),
    31 lá quá ít để mô hình hóa đủ tổ hợp điều kiện cần thiết để bắt spike.

QUAN TRỌNG: nếu m5-pipeline đổi feature (thêm/bớt/đổi tên), FEATURE_COLS
và `_build_future_row()` ở đây PHẢI được cập nhật đồng bộ, nếu không
model sẽ train với schema khác lúc serving.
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


# Phải khớp 1-1 với FINAL_COLUMNS (trừ date/item_id/store_id/sales) trong
# m5-pipeline/src/features/price_lag_features.py
FEATURE_COLS = [
    "day_of_week", "month", "is_holiday", "is_weekend", "snap",
    "week_of_year", "quarter", "day_of_month", "is_month_start", "is_month_end",
    "snap_yesterday", "snap_last7", "days_until_next_snap",
    "sell_price", "price_change", "price_change_7", "price_ratio", "days_since_price_change",
    "lag_1", "lag_2", "lag_3", "lag_5", "lag_7", "lag_14", "lag_28",
    "rolling_mean_3", "rolling_mean_7", "rolling_mean_14", "rolling_mean_28", "rolling_mean_56",
    "rolling_std_7", "rolling_std_28",
    "rolling_max_7", "rolling_min_7",
    "days_since_last_sale", "consecutive_zero",
]

LAG_WINDOWS          = [1, 2, 3, 5, 7, 14, 28]
ROLLING_MEAN_WINDOWS = [3, 7, 14, 28, 56]
ROLLING_STD_WINDOWS  = [7, 28]
ROLLING_MINMAX_WINDOWS = [7]

# Ngưỡng ép về 0 khi không có signal (không SNAP, không holiday).
# 0.5 cân bằng giữa false positive và false negative trên intermittent series.
# Không nên tăng lên ≥ 1.0 vì sẽ chặn luôn dự báo hợp lệ có giá trị thấp.
ZERO_THRESHOLD = 0.5

NO_FUTURE_SNAP_SENTINEL = 9999


class LgbmForecaster(BaseForecaster):

    MODEL_ID    = "lgbm"
    MODEL_NAME  = "LightGBM"
    DESCRIPTION = (
        "Gradient Boosting Tree — nhanh, ổn định, phù hợp với M5. "
        "36 feature (lag/rolling/price/calendar/SNAP) đồng bộ với pipeline, "
        "Tweedie loss, inference thresholding."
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
            "help": "Tốc độ học. Nhỏ hơn = cần nhiều cây hơn nhưng thường tổng quát hóa tốt hơn",
        },
        "num_leaves": {
            # 31 → 63: với 36 feature và pattern phức tạp (spike/holiday/SNAP),
            # 31 lá quá ít. 63 cho phép model học được tổ hợp điều kiện phức tạp hơn.
            "type": "int", "default": 63, "min": 4, "max": 256,
            "label": "Số lá (num_leaves)",
            "help": "Độ phức tạp mỗi cây. 63 là điểm khởi đầu tốt cho retail data",
        },
        "max_depth": {
            "type": "int", "default": -1, "min": -1, "max": 20,
            "label": "Max depth (-1 = không giới hạn)",
            "help": "-1 để không giới hạn độ sâu cây",
        },
        "min_child_samples": {
            # 20 → 5: default cũ quá cao, model quá smooth, không bắt được spike.
            # 5 vẫn chống overfit nhưng cho phép học các pattern nhỏ.
            # KHÔNG còn bị cap tại 3 trong code — giá trị ở đây được dùng trực tiếp.
            "type": "int", "default": 5, "min": 1, "max": 200,
            "label": "Min samples per leaf",
            "help": "Số mẫu tối thiểu mỗi lá. Nhỏ hơn bắt spike tốt hơn nhưng dễ overfit hơn",
        },
        "tweedie_variance_power": {
            # Tham số mới — trước đây hardcode 1.1, nay user có thể thực nghiệm.
            # 1.0 = Poisson (tối ưu cho count data đúng nghĩa, nhạy nhất với spike nhỏ)
            # 1.2 = mặc định khuyến nghị cho retail (cân bằng zeros và spikes)
            # 1.5 = nghiêng về long-tail distribution
            # 1.9 = gần Gamma (không phù hợp với nhiều zeros)
            "type": "float", "default": 1.2, "min": 1.0, "max": 1.9,
            "step": 0.1,
            "label": "Tweedie variance power",
            "help": "1.0=nhạy với spike nhỏ, 1.9=chịu đựng long-tail. Khuyến nghị: 1.2",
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
            raise ImportError("LightGBM chưa được cài đặt. Chạy: pip install lightgbm")
        self._model:     object           = None
        self._train:     pd.DataFrame     = pd.DataFrame()
        self._last_date: pd.Timestamp     = None
        self._horizon:   int              = 14
        self._full_df:   pd.DataFrame     = None  # inject từ bên ngoài trước fit()

    def fit(self, train: pd.DataFrame, params: dict[str, Any]) -> None:
        params = self.merge_params(params)
        params = self.validate_params(params)

        self._horizon   = params.pop("horizon", 14)
        self._last_date = train["date"].max()
        self._train     = train.sort_values("date").copy()

        X = train[FEATURE_COLS].fillna(0).astype("float32")
        y = train["sales"].fillna(0).astype("float32")

        self._model = lgb.LGBMRegressor(
            objective              = "tweedie",
            # Lấy từ params — không hardcode nữa, user có thể thực nghiệm qua UI
            tweedie_variance_power = params.get("tweedie_variance_power", 1.2),
            n_estimators           = params["n_estimators"],
            learning_rate          = params["learning_rate"],
            num_leaves             = params["num_leaves"],
            max_depth              = params["max_depth"],
            # Dùng đúng giá trị user cấu hình — KHÔNG còn bị cap bởi min(..., 3).
            # min(..., 3) trước đây khiến UI vô tác dụng: user set 20 nhưng model
            # luôn train với 3.
            min_child_samples      = params["min_child_samples"],
            subsample              = params["subsample"],
            colsample_bytree       = params["colsample_bytree"],
            random_state           = 42,
            verbose                = -1,
            n_jobs                 = -1,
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
            raw  = float(self._model.predict(X)[0])
            raw  = max(0.0, raw)

            # Inference thresholding — áp dụng trên raw (trước làm tròn)
            no_signal = (
                row_dict.get("snap", 0) == 0
                and row_dict.get("is_holiday", 0) == 0
            )
            if no_signal and raw < ZERO_THRESHOLD:
                raw = 0.0

            # QUAN TRỌNG: lưu raw float vào history (KHÔNG làm tròn số nguyên).
            # Trước đây `round(pred)` trong vòng lặp gây mất thông tin: model
            # dự báo 0.6 → lưu 1, 0.49 → lưu 0. Kết quả lag_1/lag_2 trong bước
            # tiếp theo nhảy 0/1 thay vì giá trị liên tục → error accumulation.
            # Chỉ làm tròn ở đầu ra cuối cùng (output_pred bên dưới).
            history_pred = raw
            output_pred  = float(round(raw))   # số nguyên cho output

            new_row = pd.DataFrame([{
                "date":        next_date,
                "sales":       history_pred,   # raw float — để lag/rolling bước sau chính xác hơn
                "sell_price":  row_dict["sell_price"],
                "day_of_week": row_dict["day_of_week"],
                "month":       row_dict["month"],
                "is_holiday":  row_dict["is_holiday"],
                "is_weekend":  row_dict["is_weekend"],
                "snap":        row_dict["snap"],
            }])
            history = pd.concat([history, new_row], ignore_index=True)
            results.append({"date": next_date.strftime("%Y-%m-%d"), "forecast": output_pred})

        return pd.DataFrame(results)

    # ------------------------------------------------------------------
    # Feature builders — PHẢI khớp 1-1 với m5-pipeline/src/features/*.py
    # ------------------------------------------------------------------

    def _build_future_row(
        self, history: pd.DataFrame, next_date: pd.Timestamp
    ) -> dict:
        """
        Tái tạo đúng logic feature engineering của pipeline cho 1 ngày
        tương lai, dựa trên `history` (dữ liệu thật + các ngày đã dự báo
        trước đó trong vòng lặp recursive).

        Tất cả rolling/lag tính trên `sales_hist` — đây là lịch sử sales
        tính đến hết ngày trước next_date (shift=1 đã có sẵn vì history
        không bao gồm next_date). Không dùng trọng số exponential.
        """
        sales_hist = history["sales"].fillna(0).to_numpy()

        row = {}

        # ---- Calendar cơ bản + mở rộng (không phụ thuộc sales) ----
        row["day_of_week"]    = int(next_date.weekday())
        row["month"]          = int(next_date.month)
        row["is_weekend"]     = int(next_date.weekday() >= 5)
        row["week_of_year"]   = int(next_date.isocalendar()[1])
        row["quarter"]        = int((next_date.month - 1) // 3 + 1)
        row["day_of_month"]   = int(next_date.day)
        row["is_month_start"] = int(next_date.is_month_start)
        row["is_month_end"]   = int(next_date.is_month_end)

        row["is_holiday"] = self._lookup(next_date, "is_holiday", 0)
        row["snap"]       = self._lookup(next_date, "snap", 0)

        # ---- SNAP history (exogenous — lịch SNAP biết trước) ----
        prev_date = next_date - pd.Timedelta(days=1)
        row["snap_yesterday"] = self._lookup(prev_date, "snap", 0)
        row["snap_last7"] = int(sum(
            self._lookup(next_date - pd.Timedelta(days=d), "snap", 0)
            for d in range(1, 8)
        ))
        row["days_until_next_snap"] = self._days_until_next_snap(next_date)

        # ---- Price features (sell_price biết trước, exogenous) ----
        sell_price = self._lookup(
            next_date, "sell_price",
            float(history["sell_price"].iloc[-1])
        )
        row["sell_price"] = sell_price
        price_prev1 = self._lookup(prev_date, "sell_price", sell_price)
        price_prev7 = self._lookup(next_date - pd.Timedelta(days=7), "sell_price", sell_price)
        row["price_change"]   = sell_price - price_prev1
        row["price_change_7"] = sell_price - price_prev7

        price_window_28 = [
            self._lookup(next_date - pd.Timedelta(days=d), "sell_price", sell_price)
            for d in range(0, 28)
        ]
        rolling_price_28 = float(np.mean(price_window_28)) if price_window_28 else sell_price
        row["price_ratio"]            = (sell_price / rolling_price_28) if rolling_price_28 else 1.0
        row["days_since_price_change"] = self._days_since_price_change(next_date, sell_price)

        # ---- Lag (tính từ sales_hist — đã bao gồm raw prediction bước trước) ----
        for w in LAG_WINDOWS:
            row[f"lag_{w}"] = float(sales_hist[-w]) if len(sales_hist) >= w else 0.0

        # ---- Rolling mean (không trọng số — phải khớp với pipeline train) ----
        for w in ROLLING_MEAN_WINDOWS:
            window = sales_hist[-w:] if len(sales_hist) >= w else sales_hist
            row[f"rolling_mean_{w}"] = float(np.mean(window)) if len(window) else 0.0

        # ---- Rolling std ----
        for w in ROLLING_STD_WINDOWS:
            window = sales_hist[-w:] if len(sales_hist) >= w else sales_hist
            row[f"rolling_std_{w}"] = float(np.std(window, ddof=1)) if len(window) > 1 else 0.0

        # ---- Rolling max/min ----
        for w in ROLLING_MINMAX_WINDOWS:
            window = sales_hist[-w:] if len(sales_hist) >= w else sales_hist
            row[f"rolling_max_{w}"] = float(np.max(window)) if len(window) else 0.0
            row[f"rolling_min_{w}"] = float(np.min(window)) if len(window) else 0.0

        # ---- Advanced demand features ----
        row["days_since_last_sale"] = self._days_since_flag(sales_hist > 0)
        row["consecutive_zero"]     = self._run_length_zero(sales_hist)

        return row

    # -- helpers --

    def _lookup(self, date: pd.Timestamp, col: str, default):
        """Tra cứu giá trị calendar/price từ full_df (parquet sẵn có ngày tương lai)."""
        if self._full_df is not None:
            match = self._full_df[self._full_df["date"] == date]
            if not match.empty and col in match.columns:
                val = match[col].iloc[0]
                if not pd.isna(val):
                    return type(default)(val)
        return default

    def _days_until_next_snap(self, next_date: pd.Timestamp) -> int:
        for d in range(0, NO_FUTURE_SNAP_SENTINEL):
            if self._lookup(next_date + pd.Timedelta(days=d), "snap", 0) == 1:
                return d
        return NO_FUTURE_SNAP_SENTINEL

    def _days_since_price_change(self, next_date: pd.Timestamp, current_price: float) -> int:
        for d in range(0, 365):
            past = self._lookup(
                next_date - pd.Timedelta(days=d + 1), "sell_price", current_price
            )
            if past != current_price:
                return d
        return 365

    @staticmethod
    def _days_since_flag(flag_hist: np.ndarray) -> int:
        """Số ngày kể từ lần True gần nhất trong lịch sử."""
        true_idx = np.where(flag_hist)[0]
        if len(true_idx) == 0:
            return int(len(flag_hist) + 1)
        return int(len(flag_hist) - 1 - true_idx[-1])

    @staticmethod
    def _run_length_zero(sales_hist: np.ndarray) -> int:
        """Độ dài chuỗi 0 liên tiếp tính từ cuối lịch sử."""
        run = 0
        for v in sales_hist[::-1]:
            if v == 0:
                run += 1
            else:
                break
        return int(run)