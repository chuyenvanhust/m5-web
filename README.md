# M5 Web — Forecasting Dashboard

Web app tích hợp `m5-pipeline` với giao diện cho phép:
- Chọn bất kỳ series nào trong 30,490 cặp item-store
- Chạy dự báo với nhiều model khác nhau
- Điều chỉnh hyperparameters trực tiếp trên UI
- Xem kết quả forecast vs actual với metrics MAE/RMSE/MAPE

---

## Cấu trúc dự án

```
m5-web/
├── backend/        # FastAPI — đọc parquet, chạy model
├── m5-pipeline/   
│   └── data/processed/sales_clean.parquet   ← bắt buộc
├── frontend/       # React + Vite — UI
└── README.md
```



## Khởi động nhanh

### Terminal 1 — Backend

```bash
cd m5-web-1
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8800
```

### Terminal 2 — Frontend

```bash
cd m5-web-1/frontend
npm install
npm run dev
```

Truy cập: **http://localhost:5173**

---

## Chi tiết xem README từng phần

- [Backend README](./backend/README.md)
- [Frontend README](./frontend/README.md)
