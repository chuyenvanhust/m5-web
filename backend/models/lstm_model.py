"""
LSTM Forecaster — Multivariate Deep Learning (Keras).
Dùng [sales, sell_price, is_holiday, is_weekend, snap] làm input thay vì
chỉ sales (univariate). MinMaxScaler chuẩn hóa toàn bộ features về [0,1]
để LSTM hội tụ ổn định. Rollout đệ quy: prediction bước t làm input bước t+1.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from backend.models.base import BaseForecaster

# Tận dụng đầy đủ 5 features từ sales_clean.parquet
LSTM_FEATURES = ["sales", "sell_price", "is_holiday", "is_weekend", "snap"]
N_FEATURES    = len(LSTM_FEATURES)


class LstmForecaster(BaseForecaster):
    MODEL_ID = "lstm"
    MODEL_NAME = "LSTM"
    DESCRIPTION = "Deep Learning (Keras LSTM Multivariate) — Sliding Window trên 5 features từ pipeline"

    DEFAULT_PARAMS = {
        "horizon":  {"type": "int", "default": 14, "min": 1, "max": 28, "label": "Horizon (ngày)"},
        "lookback": {"type": "int", "default": 7,  "min": 3, "max": 14, "label": "Lookback (ngày trước)"},
    }

    def __init__(self):
        self.model       = None
        self.lookback    = 7
        self._scaler: MinMaxScaler = None
        self._last_window: np.ndarray = None   # shape (lookback, N_FEATURES)
        self._last_date:   pd.Timestamp = None
        self._full_df:     pd.DataFrame = None  # set từ bên ngoài trước khi gọi fit()

    def fit(self, train_df: pd.DataFrame, params: dict = None) -> None:
        # Import lazy để tránh TF load khi module được import lần đầu
        from keras import Input
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense

        if params and "lookback" in params:
            self.lookback = int(params["lookback"])

        train_df = train_df.sort_values("date")
        self._last_date = train_df["date"].max()

        # Lấy đủ 5 features; dùng 0 nếu cột bị thiếu (backward-compat)
        available = [c for c in LSTM_FEATURES if c in train_df.columns]
        data = train_df[available].fillna(0).values.astype("float32")

        if len(data) <= self.lookback:
            raise ValueError(f"Chuỗi quá ngắn ({len(data)}) so với lookback ({self.lookback})")

        # Scale về [0, 1] — bắt buộc để LSTM hội tụ
        self._scaler = MinMaxScaler()
        data_scaled = self._scaler.fit_transform(data)

        # Sliding-window dataset
        X, y = [], []
        for i in range(len(data_scaled) - self.lookback):
            X.append(data_scaled[i: i + self.lookback])
            y.append(data_scaled[i + self.lookback, 0])  # predict cột sales (index 0)
        X, y = np.array(X), np.array(y)   # X: (n, lookback, n_features)

        n_feat = X.shape[2]
        self.model = Sequential([
            Input(shape=(self.lookback, n_feat)),
            LSTM(32, activation="relu"),
            Dense(1),
        ])
        self.model.compile(optimizer="adam", loss="mse")
        self.model.fit(X, y, epochs=3, batch_size=32, verbose=0)

        self._last_window = data_scaled[-self.lookback:].copy()   # (lookback, n_features)

    def _get_future_row_scaled(self, next_date: pd.Timestamp, pred_sales: float) -> np.ndarray:
        """Tạo 1 row features cho next_date, dùng full_df nếu có, rồi scale."""
        row_raw = np.zeros(N_FEATURES, dtype="float32")
        row_raw[0] = pred_sales  # sales = prediction vừa tính

        if self._full_df is not None:
            match = self._full_df[self._full_df["date"] == next_date]
            if not match.empty:
                for j, feat in enumerate(LSTM_FEATURES):
                    if feat in match.columns and feat != "sales":
                        row_raw[j] = float(match[feat].iloc[0])
        else:
            # Fallback: chỉ điền is_weekend từ ngày tháng
            row_raw[3] = int(next_date.weekday() >= 5)

        return self._scaler.transform(row_raw.reshape(1, -1))[0]

    def predict(self, horizon: int) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model chưa được train. Gọi fit() trước.")

        window = self._last_window.copy()   # (lookback, n_features)
        results = []

        for i in range(horizon):
            next_date = self._last_date + pd.Timedelta(days=i + 1)
            X = window.reshape(1, self.lookback, window.shape[1]).astype("float32")
            pred_scaled = float(self.model.predict(X, verbose=0)[0, 0])

            # Inverse-scale chỉ cột sales (index 0)
            dummy = np.zeros((1, window.shape[1]))
            dummy[0, 0] = pred_scaled
            pred = max(0.0, round(float(self._scaler.inverse_transform(dummy)[0, 0]), 1))

            results.append({
                "date":     next_date.strftime("%Y-%m-%d"),
                "forecast": pred,
            })

            # Trượt window: bỏ hàng cũ nhất, thêm row mới với exog thực tế
            next_row_scaled = self._get_future_row_scaled(next_date, pred)
            next_row_scaled[0] = pred_scaled   # đảm bảo sales dùng giá trị đã scale
            window = np.vstack([window[1:], next_row_scaled])

        return pd.DataFrame(results)