# M5 Web — Forecasting Dashboard

Web app tích hợp pipeline dữ liệu M5 với giao diện trực quan cho phép:
- Chọn bất kỳ series nào trong **30,490 cặp item-store** từ dataset Kaggle M5
- Dự báo bằng **LightGBM Fusion** (13 pretrained models, kết quả tức thì từ Kaggle) hoặc **ARIMA** (tự train theo series)
- Xem lịch sử dữ liệu thật (Public + Validation), dự báo tập **Private** (28 ngày cuối)
- **Benchmark**: chấm điểm WRMSSE của LightGBM vs ARIMA trên 100 series mẫu tập **Validation**, và so sánh hiệu năng storage DuckDB vs SQLite

---

## Phân chia dữ liệu (chuẩn Kaggle M5)

| Tập | Khoảng ngày | Mô tả |
|-----|-------------|-------|
| **Public (Train)** | d_1 → d_1913 | Dữ liệu huấn luyện công khai |
| **Validation** | d_1914 → d_1941 (28 ngày) | Có ground truth — dùng để Benchmark |
| **Private (Test)** | d_1942 → d_1969 (28 ngày) | Không có ground truth — mục tiêu Forecast |

---

## Cấu trúc dự án

```
m5-web/
├── backend/                        # FastAPI — đọc parquet, load model, chạy dự báo
│   ├── models/
│   │   ├── lgbm_model.py           # LightGBM Fusion — CSV Lookup / Realtime Inference
│   │   └── arima_model.py          # ARIMA — tự fit() mỗi lần gọi
│   ├── routers/                     (data, forecast, benchmark)
│   └── services/                    (data_service, benchmark_service, storage/...)
│
├── models/
│   └── pretrained/                  ← ĐẶT 13 MODEL .bin VÀO ĐÂY
│       ├── README.md                ← đọc trước khi deploy
│       ├── lgb_model_CA_1_v1.bin    ← 10 Store models (CA_1..4, TX_1..3, WI_1..3)
│       ├── lgb_model_CA_v1.bin      ← 3 State models (CA, TX, WI)
│       └── sub/                     ← CSV kết quả từ Kaggle Notebook
│           ├── last_submission.csv  ← kết quả fusion (F1-F28 cho toàn bộ dataset)
│           ├── store.csv            ← kết quả từ 10 store models
│           └── state.csv            ← kết quả từ 3 state models
│
├── benchmark/
│   ├── run_benchmark.py             # Chấm điểm LGBM vs ARIMA — 100 series, tập Validation
│   └── results/
│
├── m5-pipeline/                     # Xử lý dữ liệu thô M5 → parquet
│   ├── data/processed/
│   │   ├── sales_clean.parquet      ← bắt buộc (do m5-pipeline sinh ra)
│   │   └── kaggle/                  ← test_*.pkl cho 100 series (sinh bởi kaggle_fe_sampling.py)
│   └── src/features/
│       └── kaggle_fe_sampling.py    ← tạo file pkl cho 100 series Benchmark
│
├── frontend/                        # React + Vite — UI
└── README.md
```

---

## Khởi động nhanh

### Bước 0 — Chuẩn bị dữ liệu (1 lần)

```bash
cd m5-pipeline
python main.py --step all
```

### Bước 1 — Đặt model và CSV vào đúng chỗ

**13 model `.bin`** đặt vào `models/pretrained/`:
```
lgb_model_CA_1_v1.bin, lgb_model_CA_2_v1.bin, lgb_model_CA_3_v1.bin, lgb_model_CA_4_v1.bin
lgb_model_TX_1_v1.bin, lgb_model_TX_2_v1.bin, lgb_model_TX_3_v1.bin
lgb_model_WI_1_v1.bin, lgb_model_WI_2_v1.bin, lgb_model_WI_3_v1.bin
lgb_model_CA_v1.bin, lgb_model_TX_v1.bin, lgb_model_WI_v1.bin
```

**3 CSV kết quả** (output từ Kaggle Notebook) đặt vào `models/pretrained/sub/`:
```
last_submission.csv, store.csv, state.csv
```

### Bước 2 (tùy chọn) — Sinh file .pkl cho Benchmark

Chỉ cần nếu muốn chạy Benchmark với LightGBM chế độ Inference:

```bash
python m5-pipeline/src/features/kaggle_fe_sampling.py
```

### Terminal 1 — Backend

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8800
```

### Terminal 2 — Frontend

```bash
cd frontend
npm install
npm run dev
```

Truy cập: **http://localhost:5173**

### Benchmark (tuỳ chọn, qua CLI hoặc nút trên UI)

```bash
python -m benchmark.run_benchmark              # 100 series, tập Validation
python -m backend.services.storage_benchmark  # so sánh DuckDB vs SQLite
```

---

## Chi tiết xem README từng phần

- [Backend README](./backend/README.md)
- [Pretrained model README](./models/pretrained/README.md)
