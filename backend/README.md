# M5 Web — Backend (FastAPI)

API server cho M5 Forecasting web app. Đọc `sales_clean.parquet` từ `m5-pipeline` qua **DuckDB**, tích hợp **LightGBM Fusion** (13 pretrained `.bin` models) và **ARIMA**, cung cấp API cho Forecast và Benchmark.

> ⚠️ **App KHÔNG còn tự train LightGBM.** LightGBM sử dụng 13 pretrained models
> (`lgb_model_<store/state>_v1.bin`) được nạp từ `models/pretrained/`. ARIMA vẫn
> tự `fit()` mỗi request như trước — không cần pretrained.

---

## Yêu cầu

- Python 3.10+
- `m5-pipeline` đã chạy xong, có file `data/processed/sales_clean.parquet`
- 13 model `.bin` đặt vào `models/pretrained/`
- 3 CSV kết quả (`last_submission.csv`, `store.csv`, `state.csv`) đặt vào `models/pretrained/sub/`

---

## Cài đặt

```bash
# Từ thư mục m5-web/ (khuyến nghị)
pip install -r requirements.txt
```

---

## Chạy backend

```bash
# Từ thư mục gốc m5-web/
uvicorn backend.main:app --reload --port 8800
```

Server: **http://localhost:8800**  
Docs: **http://localhost:8800/docs**

---

## Kiến trúc

```
backend/
├── main.py                       # FastAPI app + CORS
├── schemas.py                    # Pydantic request/response
│
├── routers/
│   ├── data.py                   # /api/data/*       — metadata dataset
│   ├── forecast.py               # /api/forecast/*   — chạy 1 model trên 1 series
│   └── benchmark.py              # /api/benchmark/*  — đọc/trigger benchmark
│
├── models/
│   ├── base.py                   # BaseForecaster + fit_with_profiling()
│   ├── registry.py               # Auto-discover *_model.py
│   ├── arima_model.py            # Statistical baseline — tự fit() mỗi lần
│   └── lgbm_model.py             # LightGBM Fusion — CSV Lookup / Inference
│
└── services/
    ├── data_service.py           # Query qua DuckDB
    ├── benchmark_service.py      # Đọc CSV kết quả, trigger subprocess
    └── storage/                  # Layer so sánh DuckDB vs SQLite

models/pretrained/                # (ở ROOT, không phải trong backend/)
├── README.md
├── lgb_model_CA_1_v1.bin         # 10 Store models
├── lgb_model_CA_v1.bin           # 3 State models
└── sub/
    ├── last_submission.csv       # Kết quả Fusion F1-F28 (Forecast Lookup)
    ├── store.csv
    └── state.csv
```

---

## 2 Model đã tích hợp

| Model | File | Chế độ hoạt động |
|-------|------|-------------------|
| **LightGBM Fusion** | `lgbm_model.py` | **CSV Lookup** (Forecast page — tức thì từ `sub/*.csv`) hoặc **Realtime Inference** (Benchmark — chạy đệ quy với 13 `.bin` models, tính fusion weights theo kiểu Kaggle) |
| **ARIMA** | `arima_model.py` | Tự train mỗi request (statsmodels), không cần pretrained |

### LightGBM Fusion Logic

Theo kiến trúc cuộc thi Kaggle M5:
- **10 Store models**: `lgb_model_{store_id}_v1.bin` (CA_1..4, TX_1..3, WI_1..3)
- **3 State models**: `lgb_model_{state_id}_v1.bin` (CA, TX, WI)
- **Fusion**: `pred = w_store * pred_store + w_state * pred_state`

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
  "item_id":  "FOODS_1_001",
  "store_id": "CA_1",
  "model_id": "lgbm",
  "train_end": "2016-05-22",
  "params": {
    "horizon": 28,
    "forecast_mode": "csv",
    "fusion_type": "fusion"
  }
}
```

`forecast_mode`:
- `"csv"` — Lookup tức thì từ `models/pretrained/sub/` (dùng cho Forecast page)
- `"inference"` — Chạy đệ quy thực với 13 `.bin` models (dùng cho Benchmark)

`fusion_type`: `"fusion"` | `"store"` | `"state"`

### Benchmark — `/api/benchmark/*`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| GET | `/results` | Toàn bộ kết quả từng run |
| GET | `/summary` | Trung bình MAE/RMSE/WRMSSE/train_time/RAM theo model |
| POST | `/run` | Trigger benchmark background (`{"quick": true}`) |
| GET | `/storage` | Kết quả so sánh DuckDB vs SQLite |
| POST | `/storage/run` | Trigger storage benchmark background |

`benchmark/run_benchmark.py` chấm điểm **LightGBM** (Realtime Inference với 13 pretrained models) và **ARIMA** (tự train mỗi series) trên **100 series đã chọn** (`config/selected_series.csv`) trên **tập Validation** (d_1914–d_1941) vì tập Private không có ground truth.

> Chạy đủ 100 series có thể mất vài phút — nên chạy qua CLI:
> ```bash
> python -m benchmark.run_benchmark
> ```

---

## Phân chia dữ liệu (chuẩn Kaggle M5)

| Tập | Khoảng ngày | Dùng cho |
|-----|-------------|---------|
| Public (Train) | d_1 → d_1913 | Hiển thị lịch sử trên Forecast page |
| Validation | d_1914 → d_1941 | **Benchmark** — có ground truth |
| Private (Test) | d_1942 → d_1969 | **Forecast** — không có ground truth |

---

## Storage layer — DuckDB vs SQLite

```bash
python -m backend.services.storage_benchmark
```

Output: `storage_benchmark_results.csv`

---

## Troubleshooting

**`FileNotFoundError: sales_clean.parquet`**  
→ `cd m5-pipeline && python main.py`

**`FileNotFoundError: Missing pretrained model for ...`**  
→ Đặt đủ 13 file `.bin` vào `models/pretrained/`

**`FileNotFoundError: CSV file not found: .../sub/last_submission.csv`**  
→ Đặt 3 file CSV vào `models/pretrained/sub/`

**`FileNotFoundError: Test PKL not found for ...`** (Benchmark)  
→ Chạy `python m5-pipeline/src/features/kaggle_fe_sampling.py` trước

**`ImportError: lightgbm` / `statsmodels`**  
→ `pip install -r requirements.txt`

**CORS error từ frontend**  
→ Kiểm tra `allow_origins` trong `main.py` khớp với port frontend (mặc định 5173)