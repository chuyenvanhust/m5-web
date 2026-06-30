import pandas as pd
import numpy as np
from pmdarima import auto_arima
from backend.models.base import BaseForecaster

class ArimaForecaster(BaseForecaster):
    MODEL_ID = "arima"
    MODEL_NAME = "ARIMA"
    DESCRIPTION = "Statistical baseline (Auto-ARIMA) — Tự động tối ưu hóa tham số (p, d, q)"
    
    DEFAULT_PARAMS = {
        "horizon": {"type": "int", "default": 14, "min": 1, "max": 28, "label": "Horizon (ngày)"}
    }

    def __init__(self):
        self.model = None

    def fit(self, train_df: pd.DataFrame, params: dict = None) -> None:
        # Sắp xếp và đảm bảo trích xuất đúng chuỗi thời gian đơn biến
        series = train_df.sort_values('date')['sales'].values.astype('float32')
        
        try:
            # Tối ưu hóa tốc độ tìm kiếm tham số bằng stepwise=True và xấp xỉ bậc thấp
            self.model = auto_arima(
                series, start_p=1, start_q=1, max_p=2, max_q=2,
                seasonal=False, stepwise=True, 
                error_action='ignore', suppress_warnings=True
            )
        except Exception:
            # Fallback về cấu hình (1,1,1) cơ bản nếu dữ liệu không hội tụ
            from statsmodels.tsa.arima.model import ARIMA
            self.model = ARIMA(series, order=(1, 1, 1)).fit()

    def predict(self, horizon: int) -> np.ndarray:
        if hasattr(self.model, 'predict'):
            # pmdarima interface
            return self.model.predict(n_periods=horizon)
        else:
            # statsmodels fallback interface
            return self.model.forecast(steps=horizon)