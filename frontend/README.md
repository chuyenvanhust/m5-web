# M5 Web — Frontend (React + Vite)

UI cho M5 Forecasting web app.
Cho phép chọn series, chọn model, điều chỉnh hyperparameters và xem kết quả dự báo dạng chart.

---

## Yêu cầu

- Node.js 18+
- Backend đang chạy tại `http://localhost:8000`

---

## Cài đặt

```bash
# Từ thư mục m5-web/frontend/
npm install
```

---

## Chạy development

```bash
npm run dev
```

Frontend khởi động tại: **http://localhost:5173**

Vite tự proxy `/api/*` sang `http://localhost:8000` — không cần cấu hình thêm.

---

## Build production

```bash
npm run build
# Output: frontend/dist/
```

---

## Cách sử dụng

### 1. Chọn series

- Gõ vào ô tìm kiếm (ít nhất 2 ký tự, vd: `FOODS`)
- Lọc theo store nếu cần
- Click vào series trong dropdown
- Card thống kê hiện thị mean_sales, zero_ratio, demand_type

### 2. Chọn model

- Click vào model card muốn dùng (LightGBM mặc định)
- Mô tả ngắn hiện dưới tên model

### 3. Chọn train end date

- Click preset (Fold 1–8) hoặc chọn ngày tùy ý
- Data trước ngày này → train
- Data sau ngày này → actual (để so sánh nếu có)

### 4. Điều chỉnh parameters

- Kéo slider để thay đổi giá trị
- Hover icon ℹ️ để xem giải thích
- Nhấn **Reset** để về mặc định

### 5. Run Forecast

- Nhấn **▶ Run Forecast**
- Kết quả hiện trên chart với 3 đường:
  - 🔵 **Historical** — lịch sử 90 ngày trước train_end
  - 🟡 **Forecast** — dự báo horizon ngày
  - 🟢 **Actual** — giá trị thực nếu có (để so sánh)
- Bảng chi tiết bên dưới chart có thể scroll

---

## Cấu trúc thư mục

```
frontend/
├── index.html
├── vite.config.js          # Proxy /api → localhost:8000
├── tailwind.config.js
├── postcss.config.js
├── package.json
└── src/
    ├── main.jsx            # Entry point React
    ├── App.jsx             # Layout chính: Sidebar + Main
    ├── index.css           # Tailwind base
    ├── api/
    │   └── client.js       # Axios calls tới backend
    └── components/
        ├── SeriesSelector.jsx   # Tìm kiếm + chọn series
        ├── ModelSelector.jsx    # Chọn model
        ├── ParamPanel.jsx       # Dynamic form hyperparameters
        └── ForecastChart.jsx    # Chart kết quả + bảng chi tiết
```

---

## Thêm UI cho model mới

Khi thêm model mới vào backend, frontend tự động:
- Hiện model mới trong ModelSelector
- Render đúng form params theo schema (slider, select, toggle)
- Không cần sửa code frontend

---

## Troubleshooting

**Blank page / Cannot connect to backend**
→ Kiểm tra backend đang chạy: `curl http://localhost:8000/health`

**`npm install` lỗi**
→ Kiểm tra Node version: `node --version` (cần ≥ 18)

**Chart không hiện**
→ Kiểm tra console browser (F12) xem lỗi API cụ thể

**Tìm kiếm không ra kết quả**
→ Gõ ít nhất 2 ký tự. Series phải tồn tại trong `sales_clean.parquet`
