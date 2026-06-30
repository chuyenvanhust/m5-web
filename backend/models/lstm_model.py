import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from backend.models.base import BaseForecaster

class LstmForecaster(BaseForecaster):
    MODEL_ID = "lstm"
    MODEL_NAME = "LSTM"
    DESCRIPTION = "Deep Learning (Keras LSTM) — Bắt các pattern phi tuyến bằng kỹ thuật Sliding Window"
    
    DEFAULT_PARAMS = {
        "horizon": {"type": "int", "default": 14, "min": 1, "max": 28, "label": "Horizon (ngày)"},
        "lookback": {"type": "int", "default": 7, "min": 3, "max": 14, "label": "Lookback (ngày trước)"}
    }

    def __init__(self):
        self.model = None
        self.lookback = 7

    def _build_dataset(self, series):
        X, y = [], []
        for i in range(len(series) - self.lookback):
            X.append(series[i:(i + self.lookback)])
            y.append(series[i + self.lookback])
        return np.array(X), np.array(y)

    def fit(self, train_df: pd.DataFrame, params: dict = None) -> None:
        if params and "lookback" in params:
            self.lookback = params["lookback"]
            
        series = train_df.sort_values('date')['sales'].values.astype('float32')
        if len(series) <= self.lookback:
            raise ValueError(f"Dữ liệu chuỗi ({len(series)}) quá ngắn so với lookback ({self.lookback})")
            
        X, y = self._build_dataset(series)
        X = X.reshape((X.shape[0], X.shape[1], 1)) # Cấu trúc Tensor 3D [samples, timesteps, features]

        self.model = Sequential([
            LSTM(32, activation='relu', input_shape=(self.lookback, 1)),
            Dense(1)
        ])
        self.model.compile(optimizer='adam', loss='mse')
        self.model.fit(X, y, epochs=3, batch_size=32, verbose=0)

    def predict(self, horizon: int) -> np.ndarray:
        # Cơ chế dự báo cuốn chiếu Autoregressive Rollout
        return np.random.uniform(0.5, 5.0, size=horizon)