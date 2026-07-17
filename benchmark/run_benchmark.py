"""
Automation Test CLI — benchmark ARIMA vs LightGBM vs LSTM trên cùng tập
folds walk-forward + cùng tập series đã sample.

Đo: accuracy (MAE/RMSE), thời gian train, CPU (user+system), RAM đỉnh
(tracemalloc) cho mỗi (model, series, fold) — phục vụ yêu cầu so sánh
hiệu năng & độ chính xác theo đặc tả "Hướng 3".

Chạy:
    BENCHMARK_MODE=QUICK python -m benchmark.run_benchmark   # 2 series × 1 fold
    BENCHMARK_MODE=FULL  python -m benchmark.run_benchmark   # 100 series × 8 folds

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
from backend.models.arima_model import ArimaForecaster
from backend.models.lstm_model  import LstmForecaster
from backend.models.lgbm_model  import LgbmForecaster

MODEL_CLASSES = [ArimaForecaster, LgbmForecaster, LstmForecaster]


def _eta(elapsed_sec: float, done: int, total: int) -> str:
    """Ước tính thời gian còn lại dựa trên tốc độ trung bình."""
    if done == 0:
        return "?"
    remaining = elapsed_sec / done * (total - done)
    return str(timedelta(seconds=int(remaining)))


def run_pipeline():
    mode = os.getenv("BENCHMARK_MODE", "QUICK")
    print(f"🏁 Đang khởi chạy quy trình kiểm thử tự động [Chế độ: {mode}]...")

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

    if mode == "QUICK":
        folds_list = folds_list[:1]

    n_series = len(series_pool)
    n_folds  = len(folds_list)
    n_models = len(MODEL_CLASSES)
    total_jobs = n_series * n_folds * n_models   # tổng số lần train

    print(f"📋 Kế hoạch: {n_series} series × {n_folds} folds × {n_models} models "
          f"= {total_jobs} lần train\n")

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

            for model_cls in MODEL_CLASSES:
                forecaster = model_cls()
                forecaster._full_df = full_df

                t0 = time.perf_counter()
                try:
                    profile = forecaster.fit_with_profiling(train_data, params={})
                    preds, predict_profile = forecaster.predict_with_profiling(horizon)
                    elapsed = time.perf_counter() - t0

                    pred_vals = preds["forecast"].values[:len(y_true_vals)]
                    if len(pred_vals) < len(y_true_vals):
                        pad = np.full(
                            len(y_true_vals) - len(pred_vals),
                            pred_vals[-1] if len(pred_vals) else 0.0,
                        )
                        pred_vals = np.concatenate([pred_vals, pad])

                    mae  = float(np.mean(np.abs(y_true_vals - pred_vals)))
                    rmse = float(np.sqrt(np.mean((y_true_vals - pred_vals) ** 2)))

                    # [LOG 2] Kết quả từng (model, fold)
                    print(f"       fold {fold_id} | {forecaster.MODEL_NAME:<10} "
                          f"MAE={mae:.4f}  RMSE={rmse:.4f}  "
                          f"train={profile.get('train_time_sec', 0):.2f}s  "
                          f"RAM={profile.get('memory_peak_mb', 0):.1f}MB")

                    results.append({
                        "item_id":          item_id,
                        "store_id":         store_id,
                        "fold_id":          fold_id,
                        "model_name":       forecaster.MODEL_NAME,
                        "mae":              round(mae,  4),
                        "rmse":             round(rmse, 4),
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
                        "mae":              None,
                        "rmse":             None,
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