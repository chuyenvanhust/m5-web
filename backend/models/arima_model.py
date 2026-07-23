"""
ARIMA Forecaster — statistical baseline (Auto-ARIMA với exogenous variables).
Tận dụng sell_price, is_holiday, is_weekend, snap từ sales_clean.parquet
thông qua pmdarima SARIMAX interface.
"""
import pandas as pd
import numpy as np
from pmdarima import auto_arima
from backend.models.base import BaseForecaster

EXOG_COLS = ["sell_price", "is_holiday", "is_weekend", "snap"]


class ArimaForecaster(BaseForecaster):
    MODEL_ID = "arima"
    MODEL_NAME = "ARIMA"
    DESCRIPTION = "Statistical baseline (Auto-ARIMA + exog) — Tối ưu hóa (p,d,q) tự động, dùng biến ngoại sinh"

    DEFAULT_PARAMS = {
        "horizon": {"type": "int", "default": 14, "min": 1, "max": 28, "label": "Horizon (ngày)"}
    }

    def __init__(self):
        self.model = None
        self._last_date: pd.Timestamp = None
        self._is_pmdarima = True
        self._full_df: pd.DataFrame = None  # set từ bên ngoài trước khi gọi fit()
        self._has_exog = False

    def fit(self, train_df: pd.DataFrame, params: dict = None) -> None:
        train_df = train_df.sort_values("date")
        series = train_df["sales"].values.astype("float32")
        self._last_date = train_df["date"].max()

        # Dùng exog nếu các cột tồn tại trong train_df
        self._has_exog = all(c in train_df.columns for c in EXOG_COLS)
        exog = train_df[EXOG_COLS].fillna(0).values if self._has_exog else None

        try:
            self.model = auto_arima(
                series,
                exogenous=exog,
                start_p=1, start_q=1, max_p=2, max_q=2,
                seasonal=False, stepwise=True,
                error_action="ignore", suppress_warnings=True
            )
            self._is_pmdarima = True
        except Exception:
            from statsmodels.tsa.arima.model import ARIMA
            self.model = ARIMA(series, order=(1, 1, 1)).fit()
            self._is_pmdarima = False
            self._has_exog = False

    def _build_future_exog(self, horizon: int) -> np.ndarray:
        """Lấy exog từ full_df (đã có sẵn từ parquet) cho các ngày dự báo."""
        rows = []
        for i in range(horizon):
            next_date = self._last_date + pd.Timedelta(days=i + 1)
            row = [0.0, 0, int(next_date.weekday() >= 5), 0]  # defaults
            if self._full_df is not None:
                match = self._full_df[self._full_df["date"] == next_date]
                if not match.empty:
                    row = [float(match["sell_price"].iloc[0]),
                           int(match["is_holiday"].iloc[0]),
                           int(match["is_weekend"].iloc[0]),
                           int(match["snap"].iloc[0])]
            rows.append(row)
        return np.array(rows, dtype="float32")

    def predict(self, horizon: int) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model chưa được train. Gọi fit() trước.")

        future_exog = self._build_future_exog(horizon) if self._has_exog else None

        if self._is_pmdarima:
            raw = self.model.predict(n_periods=horizon, exogenous=future_exog)
        else:
            raw = self.model.forecast(steps=horizon)

        raw = np.clip(np.asarray(raw, dtype="float64"), 0.0, None)
        dates = [self._last_date + pd.Timedelta(days=i + 1) for i in range(horizon)]
        return pd.DataFrame({
            "date":     [d.strftime("%Y-%m-%d") for d in dates],
            "forecast": [round(float(v), 1) for v in raw],
        })