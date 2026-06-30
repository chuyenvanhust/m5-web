# M5 Web — Backend (FastAPI)

API server cho M5 Forecasting web app. Đọc `sales_clean.parquet` từ `m5-pipeline` qua **DuckDB**, chạy 3 model dự báo (ARIMA / LightGBM / LSTM), và cung cấp API benchmark để so sánh hiệu năng + độ chính xác giữa các model.

---

## Yêu cầu

- Python 3.10+
- `m5-pipeline` đã chạy xong, có file `data/processed/sales_clean.parquet`

---

## Cài đặt

```bash
# Từ thư mục m5-web/ (khuyến nghị — cài luôn cho cả pipeline + benchmark)
pip install -r requirements.txt

# Hoặc chỉ cài cho backend
pip install -r backend/requirements.txt
```

---

## Chạy backend

```bash
# Từ thư mục gốc m5-web/ — quan trọng, phải chạy từ đây vì dùng relative import
uvicorn backend.main:app --reload --port 8000
```

Server: **http://localhost:8000**
Docs: **http://localhost:8000/docs**

---

## Kiến trúc

```
backend/
├── main.py                       # FastAPI app + CORS
├── schemas.py                    # Pydantic request/response
├── requirements.txt
│
├── routers/
│   ├── data.py                   # /api/data/*       — metadata dataset
│   ├── forecast.py                # /api/forecast/*   — chạy 1 model trên 1 series
│   └── benchmark.py               # /api/benchmark/*  — đọc/trigger benchmark
│
├── models/
│   ├── base.py                    # BaseForecaster + fit_with_profiling()
│   ├── registry.py                # Auto-discover *_model.py
│   ├── arima_model.py             # Statistical baseline (statsmodels)
│   ├── lgbm_model.py              # Gradient boosting (LightGBM)
│   └── lstm_model.py              # Deep Learning (Keras LSTM)
│
└── services/
    ├── data_service.py            # Query qua DuckDB — interface ổn định
    ├── benchmark_service.py       # Đọc CSV kết quả, trigger subprocess
    └── storage/                   # Layer so sánh DuckDB vs SQLite
        ├── base_storage.py
        ├── duckdb_storage.py
        └── sqlite_storage.py
```

---

## 3 Model đã tích hợp

| Model | File | Loại | Đặc điểm |
|-------|------|------|----------|
| ARIMA | `arima_model.py` | Statistical | Không cần feature ngoài, chỉ dùng chuỗi sales. Có fallback order (1,1,1) nếu order phức tạp không converge |
| LightGBM | `lgbm_model.py` | Gradient Boosting | Recursive forecast, dùng đủ 11 features (calendar + lag + rolling) |
| LSTM | `lstm_model.py` | Deep Learning | Sliding window (lookback), Keras Sequential, train chậm nhất nhưng bắt pattern phi tuyến |

Cả 3 đều implement `fit_with_profiling()` và `predict_with_profiling()` — tự động đo **train_time_sec, cpu_user_sec, cpu_system_sec, memory_delta_mb** không cần code thêm gì.

---

## API Endpoints

### Data — `/api/data/*`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| GET | `/stores` | Danh sách stores |
| GET | `/search?q=FOODS&store_id=CA_1` | Tìm series theo prefix |
| GET | `/stats/{item_id}/{store_id}` | mean_sales, zero_ratio, demand_type |
| GET | `/preview/{item_id}/{store_id}` | N ngày cuối |
| GET | `/date-range` | Ngày đầu/cuối dataset |

### Forecast — `/api/forecast/*`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| GET | `/models` | Danh sách model (tự discover từ registry) |
| POST | `/run` | Chạy forecast — xem ví dụ dưới |
| GET | `/params/{model_id}` | Param schema riêng của 1 model |

```json
// POST /api/forecast/run
{
  "item_id":   "FOODS_1_001",
  "store_id":  "CA_1",
  "model_id":  "lgbm",
  "train_end": "2016-03-01",
  "params": { "horizon": 14, "n_estimators": 200 }
}
```

### Benchmark — `/api/benchmark/*`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| GET | `/results` | Toàn bộ kết quả từng run (model × series × fold) |
| GET | `/summary` | Trung bình MAE/RMSE/train_time/RAM theo model |
| POST | `/run` | Trigger benchmark background (`{"quick": true}`) |

> Benchmark **full** (100 series × 8 fold × 3 model = 2400 runs) rất lâu — nên chạy qua CLI trực tiếp:
> ```bash
> python benchmark/run_benchmark.py
> ```
> API `/api/benchmark/run` chỉ nên dùng với `quick=true` (5 series × 2 fold) để demo nhanh trên UI.

---

## Storage layer — DuckDB vs SQLite

`data_service.py` dùng **DuckDB** làm engine chính — đọc trực tiếp parquet qua `VIEW`, không cần import data.

Để so sánh hiệu năng DuckDB vs SQLite (đo setup time, query time):

```bash
cd m5-web
python -m backend.services.storage_benchmark
```

Output: `storage_benchmark_results.csv` — so sánh 4 tác vụ (setup, get single series, aggregate, range filter) giữa 2 storage engine.

---

## Thêm model mới

```python
# backend/models/<tên>_model.py
from .base import BaseForecaster
import pandas as pd

class ProphetForecaster(BaseForecaster):
    MODEL_ID    = "prophet"
    MODEL_NAME  = "Prophet"
    DESCRIPTION = "Facebook Prophet — tốt với seasonality"

    DEFAULT_PARAMS = {
        "horizon": {"type": "int", "default": 14, "min": 1, "max": 56,
                    "label": "Horizon (ngày)", "help": "Số ngày dự báo"},
    }

    def fit(self, train: pd.DataFrame, params: dict) -> None:
        ...

    def predict(self, horizon: int) -> pd.DataFrame:
        ...
```

Không cần sửa file nào khác — `registry.py` tự discover, UI tự render form params, `benchmark/run_benchmark.py` tự thêm model mới vào vòng lặp so sánh.

---

## Troubleshooting

**`FileNotFoundError: sales_clean.parquet`**
→ `cd m5-pipeline && python main.py`

**`ImportError: tensorflow` / `statsmodels` / `lightgbm`**
→ `pip install -r requirements.txt`

**LSTM lỗi "Series quá ngắn"**
→ Giảm `lookback` trong params hoặc chọn series có nhiều hơn `lookback` ngày data

**ARIMA chạy rất lâu hoặc không converge**
→ Đã có fallback tự động về order (1,1,1). Nếu vẫn lỗi, kiểm tra series có toàn giá trị 0 không

**CORS error từ frontend**
→ Kiểm tra `allow_origins` trong `main.py` khớp với port frontend (mặc định 5173)