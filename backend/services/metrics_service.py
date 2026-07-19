"""
metrics_service.py — Các hàm tính accuracy metrics dùng CHUNG cho:
  - backend/routers/forecast.py   (dự báo 1 series, có actual để so sánh)
  - benchmark/run_benchmark.py    (walk-forward benchmark nhiều series/model)
  - benchmark/tune_params.py      (objective function cho Optuna)

Trước đây `_compute_metrics()` chỉ tồn tại (trùng lặp logic) trong
forecast.py. Nay tách ra đây để benchmark/tuning dùng lại đúng 1 công thức,
tránh lệch kết quả giữa "Forecast" và "Benchmark".

=== Về WRMSSE trong project này (đọc kỹ trước khi dùng) ===
WRMSSE gốc của cuộc thi M5 tổng hợp RMSSE có trọng số trên 12 cấp phân cấp
(tổng toàn chuỗi, bang, cửa hàng, danh mục, khoa, item...) trên TOÀN BỘ
30,490 series. Project này chỉ dự báo ở cấp thấp nhất — từng cặp
(item_id, store_id) — nên WRMSSE tính ở đây là XẤP XỈ ở cấp Level-12
(không phải con số WRMSSE chính thức so với toàn bộ cuộc thi M5):

    WRMSSE ≈ Σ (weight_i * RMSSE_i) / Σ weight_i

trong đó weight_i = tỷ trọng doanh thu (sales * sell_price) của series i
trong 28 ngày cuối trước train_end, SO VỚI TOÀN BỘ doanh thu công ty cùng
kỳ (xem DataService.get_series_weights_batch). Việc chia lại cho Σweight_i
là chuẩn hoá trong phạm vi tập được đánh giá:
  - Ở trang Forecast (1 series duy nhất) → WRMSSE sẽ TRÙNG với RMSSE, vì
    trọng số chỉ có ý nghĩa phân biệt khi so sánh NHIỀU series cùng lúc.
  - Ở Benchmark (N series × M folds) → WRMSSE là trung bình RMSSE có trọng
    số doanh thu, phản ánh model nào chính xác hơn trên các mặt hàng có
    doanh thu lớn (đúng tinh thần "Chuyển trọng tâm đánh giá sang WRMSSE"
    trong báo cáo).
"""
from typing import Optional, Hashable
import numpy as np


def compute_point_metrics(
    actual: list[float],
    forecast: list[float],
    train_series: Optional[list[float]] = None,
) -> dict:
    """
    Tính MAE, RMSE, RMSSE (nếu có train_series) và MAPE (chỉ trên actual > 0).

    RMSSE (Root Mean Squared Scaled Error) — thước đo chính thức M5:
        RMSSE = RMSE / RMSE_naive
        RMSE_naive = sqrt(mean((y[t] - y[t-1])^2)) trên tập train
    Giá trị < 1.0 nghĩa là model tốt hơn naive forecast (lấy ngày hôm qua
    làm dự báo cho hôm nay).
    """
    if not actual or not forecast:
        return {}

    n = min(len(actual), len(forecast))
    a = np.array(actual[:n], dtype=float)
    f = np.array(forecast[:n], dtype=float)

    mae = float(np.mean(np.abs(a - f)))
    rmse = float(np.sqrt(np.mean((a - f) ** 2)))

    # MAPE chỉ tính trên actual > 0 — tránh chia cho 0 (phổ biến ở intermittent demand)
    nonzero = a > 0
    mape = (
        float(np.mean(np.abs((a[nonzero] - f[nonzero]) / a[nonzero])) * 100)
        if nonzero.any() else None
    )

    rmsse = None
    if train_series is not None and len(train_series) >= 2:
        t = np.array(train_series, dtype=float)
        naive_rmse = float(np.sqrt(np.mean((t[1:] - t[:-1]) ** 2)))
        if naive_rmse > 0:
            rmsse = round(rmse / naive_rmse, 4)

    metrics = {"mae": round(mae, 4), "rmse": round(rmse, 4)}
    if rmsse is not None:
        metrics["rmsse"] = rmsse
    if mape is not None:
        metrics["mape"] = round(mape, 2)
    return metrics


def weighted_rmsse(
    rmsse_by_key: dict[Hashable, Optional[float]],
    weight_by_key: dict[Hashable, float],
) -> Optional[float]:
    """
    WRMSSE xấp xỉ (xem docstring module ở trên) — trung bình RMSSE có
    trọng số doanh thu, CHUẨN HOÁ lại trong phạm vi các key được truyền vào.

    rmsse_by_key  : {key: rmsse_value | None} — key bất kỳ (thường là
                    (item_id, store_id) hoặc (item_id, store_id, fold_id)).
                    Entry có rmsse=None (model lỗi/không tính được) bị bỏ qua.
    weight_by_key : {key: weight} — PHẢI dùng cùng hệ key với rmsse_by_key.

    Trả về None nếu không có entry hợp lệ nào.
    Nếu tổng trọng số = 0 (vd toàn bộ series không có sell_price/doanh thu)
    → fallback về trung bình cộng KHÔNG trọng số, để vẫn trả ra một con số
    hữu ích thay vì None.
    """
    valid = {k: v for k, v in rmsse_by_key.items() if v is not None}
    if not valid:
        return None

    total_w = 0.0
    weighted_sum = 0.0
    for k, rmsse in valid.items():
        w = weight_by_key.get(k, 0.0) or 0.0
        weighted_sum += w * rmsse
        total_w += w

    if total_w <= 0:
        return round(float(np.mean(list(valid.values()))), 4)

    return round(weighted_sum / total_w, 4)