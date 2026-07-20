"""
Automation Test CLI — benchmark ARIMA vs LightGBM vs LSTM trên cùng tập
folds walk-forward + cùng tập series đã sample.

Đo: accuracy (MAE/RMSE/RMSSE/WRMSSE), thời gian train, CPU (user+system), RAM
đỉnh (tracemalloc) cho mỗi (model, series, fold) — phục vụ yêu cầu so sánh
hiệu năng & độ chính xác theo đặc tả "Hướng 3".

=== Thay đổi so với bản trước ===
1. Thêm RMSSE (dùng backend/services/metrics_service.py — CÙNG công thức với
   trang Forecast, tránh lệch kết quả giữa 2 nơi).
2. Thêm "weight" (tỷ trọng doanh thu, Level-12 — DataService.get_series_weights_batch)
   cho từng (series, fold), tính 1 LẦN cho mỗi fold (không phụ thuộc model) rồi
   dùng lại cho cả 3 model — tránh N+1 query.
   → benchmark_service.get_summary() dùng 2 cột "rmsse" + "weight" này để tính
     WRMSSE tổng hợp theo model (xem metrics_service.weighted_rmsse).
3. Thêm biến môi trường BENCHMARK_PARAM_MODE:
     - "manual"  (mặc định, GIỮ NGUYÊN hành vi cũ): mỗi model train với
       params={} → dùng DEFAULT_PARAMS như trước giờ.
     - "optimal": mỗi model train với bộ tham số tối ưu đã tune bằng Optuna
       (benchmark/tune_params.py). Model chưa tune → tự fallback về DEFAULT_PARAMS.
   Cột "param_mode" được ghi vào CSV để biết run nào dùng chế độ nào.

4. Benchmark GIỜ CHỈ CHẤM ĐIỂM TRÊN FOLD 4 (hold-out). tune_params.py chỉ
   tune trên fold 1, 2, 3 — fold 4 không bao giờ lọt vào tuning, nên dùng
   fold 4 để benchmark cho kết quả không bị leakage (không đo trên đúng dữ
   liệu đã dùng để chọn tham số).

Chạy:
    BENCHMARK_MODE=QUICK python -m benchmark.run_benchmark   # 2 series × fold 4
    BENCHMARK_MODE=FULL  python -m benchmark.run_benchmark   # 100 series × fold 4
    BENCHMARK_PARAM_MODE=optimal python -m benchmark.run_benchmark  # dùng tham số đã tune (trên fold 1,2,3)

Output: benchmark/results/benchmark_results.csv
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timedelta

sys.path.append(str(Path(__file__).resolve().parent.parent))

from backend.services.data_service import get_data_service
from backend.services.metrics_service import compute_point_metrics
from backend.services.tuning_service import load_best_entry_for_model
from backend.models.arima_model import ArimaForecaster

from backend.models.lgbm_model  import LgbmForecaster

MODEL_CLASSES = [ArimaForecaster, LgbmForecaster]


def _eta(elapsed_sec: float, done: int, total: int) -> str:
    """Ước tính thời gian còn lại dựa trên tốc độ trung bình."""
    if done == 0:
        return "?"
    remaining = elapsed_sec / done * (total - done)
    return str(timedelta(seconds=int(remaining)))


def _resolve_params(model_cls, param_mode: str) -> dict:
    """
    Trả về params dùng để fit(), theo param_mode:
      - "manual"  → {} (model.fit sẽ tự merge với DEFAULT_PARAMS, y hệt bản cũ)
      - "optimal" → tham số tối ưu từ best_params.json, nếu có:
          + Model có bucket (LightGBM, entry["mode"]=="per_bucket"): trả về
            {"bucket_overrides": {...}} — MỖI bucket (near/mid/far) dùng
            ĐÚNG bộ tham số riêng đã tune (xem tune_model_bucketed trong
            tune_params.py và LgbmForecaster.fit()). Trước đây dùng
            `load_best_params_for_model()` (chỉ đọc field "params" phẳng)
            nên LUÔN trả None cho entry per_bucket — đã sửa, đọc entry ĐẦY
            ĐỦ qua `load_best_entry_for_model()`.
          + Model KHÔNG có bucket (ARIMA/LSTM): trả về entry["params"] như cũ.
        Nếu chưa tune hoặc không có kết quả hợp lệ → fallback về {} (in cảnh
        báo 1 lần cho mỗi model qua caller).
    """
    if param_mode != "optimal":
        return {}

    entry = load_best_entry_for_model(model_cls.MODEL_ID)
    if not entry:
        return {}

    if entry.get("mode") == "per_bucket":
        bucket_overrides = {
            label: info["params"]
            for label, info in entry.get("bucket_overrides", {}).items()
            if info.get("params")
        }
        return {"bucket_overrides": bucket_overrides} if bucket_overrides else {}

    return dict(entry["params"]) if entry.get("params") else {}


def run_pipeline():
    mode = os.getenv("BENCHMARK_MODE", "QUICK")
    param_mode = os.getenv("BENCHMARK_PARAM_MODE", "manual")
    if param_mode not in ("manual", "optimal"):
        param_mode = "manual"

    print(f"🏁 Đang khởi chạy quy trình kiểm thử tự động "
          f"[Chế độ: {mode} | Tham số: {param_mode}]...")

    _BASE = Path(__file__).resolve().parent.parent

    # ── Đọc 100 series mẫu ───────────────────────────────────────────────────
    selected_series_path = _BASE / "config" / "selected_series.csv"
    if not selected_series_path.exists():
        selected_series_path = _BASE / "m5-pipeline" / "config" / "selected_series.csv"
    if not selected_series_path.exists():
        print(f"❌ Không tìm thấy selected_series.csv")
        return

    series_pool = pd.read_csv(selected_series_path)
    if mode == "QUICK":
        series_pool = series_pool.head(2)

    # ── Đọc walk-forward folds ────────────────────────────────────────────────
    folds_path = _BASE / "config" / "folds.json"
    if not folds_path.exists():
        folds_path = _BASE / "m5-pipeline" / "config" / "folds.json"
    if not folds_path.exists():
        print(f"❌ Không tìm thấy folds.json")
        return

    with open(folds_path, "r", encoding="utf-8") as f:
        folds_list = json.load(f)

    # CHỈ chấm điểm benchmark trên fold 4 — đây là fold HOLD-OUT, không hề
    # được dùng trong Optuna tuning (benchmark/tune_params.py chỉ tune trên
    # fold 1, 2, 3 — xem _load_folds() ở đó). Nhờ tách biệt này, kết quả
    # benchmark (đặc biệt ở BENCHMARK_PARAM_MODE=optimal) phản ánh đúng khả
    # năng tổng quát hoá của bộ tham số đã tune, tránh data leakage (tune
    # và chấm điểm trên cùng dữ liệu).
    folds_list = [f for f in folds_list if f.get("fold", f.get("fold_id")) == 4]
    if not folds_list:
        print("❌ Không tìm thấy fold 4 trong folds.json — không thể benchmark.")
        return

    n_series = len(series_pool)
    n_folds  = len(folds_list)
    n_models = len(MODEL_CLASSES)
    total_jobs = n_series * n_folds * n_models   # tổng số lần train

    print(f"📋 Kế hoạch: {n_series} series × {n_folds} folds × {n_models} models "
          f"= {total_jobs} lần train\n")

    # ── Params theo param_mode — resolve 1 lần cho mỗi model (không đổi giữa
    #    các series/fold) ────────────────────────────────────────────────────
    params_by_model = {}
    for model_cls in MODEL_CLASSES:
        params = _resolve_params(model_cls, param_mode)
        params_by_model[model_cls] = params
        if param_mode == "optimal" and not params:
            print(f"⚠️  {model_cls.MODEL_NAME}: chưa có tham số tối ưu — "
                  f"dùng DEFAULT_PARAMS (hãy chạy `python -m benchmark.tune_params` trước).")

    # ── Vòng lặp chính ───────────────────────────────────────────────────────
    db         = get_data_service()
    results    = []
    done_jobs  = 0
    wall_start = time.perf_counter()

    for s_idx, (_, row) in enumerate(series_pool.iterrows(), 1):
        item_id  = row["item_id"]
        store_id = row["store_id"]

        # [LOG 1] Bắt đầu mỗi series mới
        print(f"[{s_idx:>3}/{n_series}] Series: {item_id}/{store_id}")

        full_df = db.get_series(item_id, store_id)
        if full_df.empty:
            print(f"       ⚠️  Không tìm thấy data — bỏ qua")
            continue

        full_df["date_str"] = full_df["date"].dt.strftime("%Y-%m-%d")

        for f_idx, fold in enumerate(folds_list, 1):
            fold_id = fold.get("fold", fold.get("fold_id", f_idx))

            train_data = full_df[
                (full_df["date_str"] >= fold["train_start"]) &
                (full_df["date_str"] <= fold["train_end"])
            ].copy()
            test_data = full_df[
                (full_df["date_str"] >= fold["test_start"]) &
                (full_df["date_str"] <= fold["test_end"])
            ].copy()

            if train_data.empty or test_data.empty:
                continue

            horizon     = len(test_data)
            y_true_vals = test_data["sales"].values

            # Trọng số doanh thu (Level-12) cho (item, store) tại fold này —
            # tính 1 lần, dùng chung cho cả 3 model bên dưới.
            weight = db.get_series_weights_batch(
                [(item_id, store_id)], fold["train_end"]
            ).get((item_id, store_id), 0.0)

            for model_cls in MODEL_CLASSES:
                forecaster = model_cls()
                forecaster._full_df = full_df

                t0 = time.perf_counter()
                try:
                    fit_params = params_by_model[model_cls].copy()
                    profile = forecaster.fit_with_profiling(train_data, params=fit_params)
                    preds, predict_profile = forecaster.predict_with_profiling(horizon)
                    elapsed = time.perf_counter() - t0

                    pred_vals = preds["forecast"].values[:len(y_true_vals)]
                    if len(pred_vals) < len(y_true_vals):
                        pad = np.full(
                            len(y_true_vals) - len(pred_vals),
                            pred_vals[-1] if len(pred_vals) else 0.0,
                        )
                        pred_vals = np.concatenate([pred_vals, pad])

                    point_metrics = compute_point_metrics(
                        y_true_vals.tolist(), pred_vals.tolist(),
                        train_series=train_data["sales"].fillna(0).tolist(),
                    )
                    mae   = point_metrics.get("mae")
                    rmse  = point_metrics.get("rmse")
                    rmsse = point_metrics.get("rmsse")

                    # [LOG 2] Kết quả từng (model, fold)
                    print(f"       fold {fold_id} | {forecaster.MODEL_NAME:<10} "
                          f"MAE={mae:.4f}  RMSE={rmse:.4f}  "
                          f"RMSSE={rmsse if rmsse is not None else float('nan'):.4f}  "
                          f"train={profile.get('train_time_sec', 0):.2f}s  "
                          f"RAM={profile.get('memory_peak_mb', 0):.1f}MB")

                    results.append({
                        "item_id":          item_id,
                        "store_id":         store_id,
                        "fold_id":          fold_id,
                        "model_name":       forecaster.MODEL_NAME,
                        "param_mode":       param_mode,
                        "mae":              mae,
                        "rmse":             rmse,
                        "rmsse":            rmsse,
                        "weight":           round(float(weight), 8),
                        "train_time_sec":   profile.get("train_time_sec",   0.0),
                        "predict_time_sec": predict_profile.get("predict_time_sec", 0.0),
                        "cpu_user_sec":     profile.get("cpu_user_sec"),
                        "cpu_system_sec":   profile.get("cpu_system_sec"),
                        "peak_memory_mb":   profile.get("memory_peak_mb",   0.0),
                        "memory_delta_mb":  profile.get("memory_delta_mb"),
                        "status":           "ok",
                    })

                except Exception as e:
                    elapsed = time.perf_counter() - t0
                    # [LOG 3] Lỗi từng model — không làm sập vòng lặp
                    print(f"       fold {fold_id} | {model_cls.__name__:<10} "
                          f"❌ {e}")
                    results.append({
                        "item_id":          item_id,
                        "store_id":         store_id,
                        "fold_id":          fold_id,
                        "model_name":       getattr(model_cls, "MODEL_NAME", model_cls.__name__),
                        "param_mode":       param_mode,
                        "mae":              None,
                        "rmse":             None,
                        "rmsse":            None,
                        "weight":           round(float(weight), 8),
                        "train_time_sec":   None,
                        "predict_time_sec": None,
                        "cpu_user_sec":     None,
                        "cpu_system_sec":   None,
                        "peak_memory_mb":   None,
                        "memory_delta_mb":  None,
                        "status":           f"error: {e}",
                    })

                done_jobs += 1

        # [LOG 4] Tổng kết sau mỗi series: % hoàn thành + ETA
        wall_elapsed = time.perf_counter() - wall_start
        print(f"       ✓ Series xong — "
              f"{done_jobs}/{total_jobs} jobs "
              f"({100*done_jobs/total_jobs:.1f}%)  "
              f"ETA: {_eta(wall_elapsed, done_jobs, total_jobs)}\n")

    # ── Ghi kết quả ──────────────────────────────────────────────────────────
    output_dir = _BASE / "benchmark" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_dir / "benchmark_results.csv", index=False)

    total_wall = time.perf_counter() - wall_start
    print(f"✅ Quy trình kiểm thử hoàn tất — {len(results)} record(s) "
          f"ghi vào benchmark/results/benchmark_results.csv "
          f"(tổng {str(timedelta(seconds=int(total_wall)))})")


if __name__ == "__main__":
    run_pipeline()