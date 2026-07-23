"""
Benchmark CLI — chấm điểm LightGBM (pretrained) vs ARIMA (tự train mỗi
series) trên 100 series đã chọn (config/selected_series.csv), fold hold-out
(fold 4 trong folds.json).

=== Khác với bản trước (đã bỏ phần tune/train online) ===
1. LightGBM KHÔNG train ở đây nữa — chỉ `LgbmForecaster.load_pretrained(store_id)`
   (đọc models/pretrained/, xem models/pretrained/README.md) rồi predict.
   Model được cache theo store_id (load 1 lần, dùng lại cho mọi series cùng
   store) — phản ánh đúng thực tế production: pretrained model load 1 lần,
   phục vụ nhiều request. train_time_sec của LightGBM luôn = 0 (không train).
   Store nào chưa có pretrained model → LightGBM bị bỏ qua cho series thuộc
   store đó (status="no_pretrained_model"), KHÔNG làm crash toàn bộ benchmark.
2. ARIMA vẫn tự fit() mỗi series như cũ — đo train_time_sec/CPU/RAM đầy đủ.
3. Đã bỏ hẳn khái niệm param_mode "optimal"/Optuna — mọi model chạy với
   DEFAULT_PARAMS (params={}).
4. Chỉ chấm trên fold 4 (hold-out, xa nhất) — đơn giản hoá so với bản
   nhiều-fold trước đây, vì không còn nhu cầu tách fold-dùng-để-tune khỏi
   fold-dùng-để-benchmark.

Chạy:
    python -m benchmark.run_benchmark              # đủ 100 series
    BENCHMARK_QUICK=1 python -m benchmark.run_benchmark   # 5 series đầu (demo nhanh)

Output: benchmark/results/benchmark_results.csv
"""
import os
import sys
import json
import time
import tracemalloc
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timedelta

sys.path.append(str(Path(__file__).resolve().parent.parent))

from backend.services.data_service import get_data_service
from backend.services.metrics_service import compute_point_metrics
from backend.models.arima_model import ArimaForecaster
from backend.models.lgbm_model import LgbmForecaster
from benchmark.wrmsse_evaluator import SampledWRMSSE

_BASE = Path(__file__).resolve().parent.parent


def _eta(elapsed_sec: float, done: int, total: int) -> str:
    if done == 0:
        return "?"
    remaining = elapsed_sec / done * (total - done)
    return str(timedelta(seconds=int(remaining)))


def _empty_result(item_id, store_id, fold_id, model_name, weight, status):
    return {
        "item_id": item_id, "store_id": store_id, "fold_id": fold_id,
        "model_name": model_name, "mae": None, "rmse": None, "rmsse": None,
        "weight": round(float(weight), 8), "train_time_sec": None,
        "predict_time_sec": None, "cpu_user_sec": None, "cpu_system_sec": None,
        "peak_memory_mb": None, "memory_delta_mb": None, "status": status,
    }


def _score(item_id, store_id, fold_id, model_name, y_true_vals, pred_vals,
           train_sales, weight, train_time_sec, predict_time_sec,
           cpu_user_sec, cpu_system_sec, peak_memory_mb, memory_delta_mb):
    pred_vals = np.asarray(pred_vals, dtype="float64")[: len(y_true_vals)]
    if len(pred_vals) < len(y_true_vals):
        pad = np.full(len(y_true_vals) - len(pred_vals), pred_vals[-1] if len(pred_vals) else 0.0)
        pred_vals = np.concatenate([pred_vals, pad])

    point_metrics = compute_point_metrics(y_true_vals.tolist(), pred_vals.tolist(), train_series=train_sales)
    return {
        "item_id": item_id, "store_id": store_id, "fold_id": fold_id,
        "model_name": model_name,
        "mae": point_metrics.get("mae"), "rmse": point_metrics.get("rmse"),
        "rmsse": point_metrics.get("rmsse"), "weight": round(float(weight), 8),
        "train_time_sec": train_time_sec, "predict_time_sec": predict_time_sec,
        "cpu_user_sec": cpu_user_sec, "cpu_system_sec": cpu_system_sec,
        "peak_memory_mb": peak_memory_mb, "memory_delta_mb": memory_delta_mb,
        "status": "ok",
    }


def _predict_lgbm_profiled(model: LgbmForecaster, item_id: str, store_id: str, horizon: int, test_start_date: str):
    """Đo thời gian + RAM đỉnh CHỈ CHO PREDICT."""
    tracemalloc.start()
    t0 = time.perf_counter()
    preds = model.predict_series(
        item_id, store_id, horizon, 
        param_mode="inference", fusion_type="fusion", start_date=test_start_date
    )
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return preds, elapsed, round(peak_bytes / (1024 ** 2), 2)


def run_pipeline():
    size_str = os.getenv("BENCHMARK_SIZE", "100")
    try:
        size = int(size_str)
    except ValueError:
        size = 100

    print(f"🏁 Đang khởi chạy benchmark [SIZE = {size} series]...")

    # ── Đọc series mẫu ───────────────────────────────────────────────────────
    csv_name = "selected_series_1000.csv" if size >= 1000 else "selected_series.csv"
    selected_series_path = _BASE / "config" / csv_name
    if not selected_series_path.exists():
        selected_series_path = _BASE / "m5-pipeline" / "config" / csv_name
    if not selected_series_path.exists():
        print(f"❌ Không tìm thấy {csv_name} — chạy `python m5-pipeline/main.py` trước.")
        return

    series_pool = pd.read_csv(selected_series_path)
    if size < len(series_pool):
        series_pool = series_pool.head(size)

    # ── Đọc cấu hình m5_splits.json (chấm điểm trên Validation set) ────────────
    splits_path = _BASE / "config" / "m5_splits.json"
    if not splits_path.exists():
        print("❌ Không tìm thấy m5_splits.json")
        return

    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    train_start = splits["public"]["start"]
    train_end = splits["public"]["end"]
    test_start = splits["validation"]["start"]
    test_end = splits["validation"]["end"]
    fold_id = "Validation"

    n_series = len(series_pool)
    print(f"📋 Kế hoạch: {n_series} series × Tập {fold_id} ({test_start} đến {test_end}) × 2 model\n")

    db = get_data_service()
    results = []
    done_jobs = 0
    total_jobs = n_series * 2
    wall_start = time.perf_counter()

    # Collectors for WRMSSE — {(item_id, store_id): array}
    arima_forecasts: dict = {}
    lgbm_forecasts:  dict = {}
    actuals_map:     dict = {}

    # Cache model pretrained theo store_id — load 1 lần, dùng lại cho mọi
    # series cùng store (đúng tinh thần production: load 1 lần, serve nhiều).
    lgbm_cache: dict[str, LgbmForecaster | None] = {}

    for s_idx, (_, row) in enumerate(series_pool.iterrows(), 1):
        item_id, store_id = row["item_id"], row["store_id"]
        print(f"[{s_idx:>3}/{n_series}] Series: {item_id}/{store_id}")

        full_df = db.get_series(item_id, store_id)
        if full_df.empty:
            print("       ⚠️  Không tìm thấy data — bỏ qua")
            continue
        full_df["date_str"] = full_df["date"].dt.strftime("%Y-%m-%d")

        train_data = full_df[(full_df["date_str"] >= train_start) & (full_df["date_str"] <= train_end)].copy()
        test_data = full_df[(full_df["date_str"] >= test_start) & (full_df["date_str"] <= test_end)].copy()
        if train_data.empty or test_data.empty:
            print(f"       ⚠️  Dữ liệu rỗng: train={len(train_data)}, test={len(test_data)} — bỏ qua")
            continue

        horizon = len(test_data)
        y_true_vals = test_data["sales"].values
        train_sales = train_data["sales"].fillna(0).tolist()
        weight = db.get_series_weights_batch([(item_id, store_id)], train_end).get((item_id, store_id), 0.0)

        # ── ARIMA: tự train mỗi series (đo đầy đủ fit + predict) ────────────
        try:
            forecaster = ArimaForecaster()
            forecaster._full_df = full_df
            profile = forecaster.fit_with_profiling(train_data, params={"horizon": horizon})
            preds, predict_profile = forecaster.predict_with_profiling(horizon)
            row_result = _score(
                item_id, store_id, fold_id, forecaster.MODEL_NAME, y_true_vals,
                preds["forecast"].values, train_sales, weight,
                profile.get("train_time_sec", 0.0), predict_profile.get("predict_time_sec", 0.0),
                profile.get("cpu_user_sec"), profile.get("cpu_system_sec"),
                profile.get("memory_peak_mb", 0.0), profile.get("memory_delta_mb"),
            )
            # collect for WRMSSE
            arima_forecasts[(item_id, store_id)] = preds["forecast"].values
            actuals_map[(item_id, store_id)] = y_true_vals
            print(f"       {forecaster.MODEL_NAME:<10} MAE={row_result['mae']:.4f}  "
                  f"RMSE={row_result['rmse']:.4f}  train={row_result['train_time_sec']:.2f}s  "
                  f"RAM={row_result['peak_memory_mb']:.1f}MB")
        except Exception as e:
            print(f"       ARIMA ❌ {e}")
            row_result = _empty_result(item_id, store_id, fold_id, "ARIMA", weight, f"error: {e}")
        results.append(row_result)
        done_jobs += 1

        # ── LightGBM: CHỈ load pretrained + predict (không train) ───────────
        if store_id not in lgbm_cache:
            try:
                lgbm_cache[store_id] = LgbmForecaster.load_pretrained(store_id)
                print(f"       ✓ Đã load pretrained model cho {store_id} (cache lại cho các series sau)")
            except FileNotFoundError:
                lgbm_cache[store_id] = None
                print(f"       ⚠️  Chưa có pretrained model cho {store_id} — bỏ qua LightGBM cho store này")

        model = lgbm_cache[store_id]
        if model is None:
            results.append(_empty_result(item_id, store_id, fold_id, "LightGBM", weight, "no_pretrained_model"))
        else:
            try:
                model._full_df = full_df
                preds, predict_time, peak_mb = _predict_lgbm_profiled(model, item_id, store_id, horizon, test_start)
                row_result = _score(
                    item_id, store_id, fold_id, model.MODEL_NAME, y_true_vals,
                    preds["forecast"].values, train_sales, weight,
                    0.0, predict_time, None, None, peak_mb, None,
                )
                # collect for WRMSSE
                lgbm_forecasts[(item_id, store_id)] = preds["forecast"].values
                print(f"       {model.MODEL_NAME:<10} MAE={row_result['mae']:.4f}  "
                      f"RMSE={row_result['rmse']:.4f}  predict={predict_time:.3f}s  RAM={peak_mb:.1f}MB")
            except Exception as e:
                print(f"       LightGBM ❌ {e}")
                row_result = _empty_result(item_id, store_id, fold_id, "LightGBM", weight, f"error: {e}")
            results.append(row_result)
        done_jobs += 1

        wall_elapsed = time.perf_counter() - wall_start
        print(f"       ✓ {done_jobs}/{total_jobs} jobs ({100*done_jobs/total_jobs:.1f}%)  "
              f"ETA: {_eta(wall_elapsed, done_jobs, total_jobs)}\n")

    # ── Ghi kết quả ──────────────────────────────────────────────────────────
    output_dir = _BASE / "benchmark" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_dir / "benchmark_results.csv", index=False)

    total_wall = time.perf_counter() - wall_start
    print(f"\n✅ Benchmark hoàn tất — {len(results)} record(s) ghi vào "
          f"benchmark/results/benchmark_results.csv (tổng {str(timedelta(seconds=int(total_wall)))})")

    # ── Tính WRMSSE chính xác (chuẩn Kaggle Level-12) ───────────────────────
    # Validation split: d_1886..d_1913 là train window cuối; test = d_1914..d_1941
    # train_end_d = 1913 (ngày cuối TRƯỚC khi test bắt đầu)
    evaluated_ids = list(actuals_map.keys())
    if evaluated_ids:
        print("\n📐 Đang tính WRMSSE (chuẩn Kaggle Level-12)...")
        try:
            train_end_d = 1913  # Validation fold: test = d_1914..d_1941
            evaluator = SampledWRMSSE(
                sampled_ids=evaluated_ids,
                train_end_d=train_end_d,
                horizon=28,
            )

            wrmsse_rows = []
            for model_name, fcst_map in [
                ("ARIMA",                    arima_forecasts),
                ("LightGBM Fusion (Kaggle)", lgbm_forecasts),
            ]:
                if not fcst_map:
                    continue
                out = evaluator.compute_wrmsse(fcst_map, actuals_map)
                print(f"   {model_name:<28} WRMSSE={out['wrmsse']:.4f}  (n={out['n_valid']} series)")
                wrmsse_rows.append({
                    "model_name": model_name,
                    "wrmsse":     out["wrmsse"],
                    "n_series":   out["n_valid"],
                    "fold_id":    fold_id,
                })

            if wrmsse_rows:
                wrmsse_df = pd.DataFrame(wrmsse_rows)
                wrmsse_df.to_csv(output_dir / "wrmsse_summary.csv", index=False)
                print(f"   📄 Đã ghi benchmark/results/wrmsse_summary.csv")
        except Exception as e:
            print(f"   ⚠️  Không tính được WRMSSE: {e}")
            import traceback; traceback.print_exc()


if __name__ == "__main__":
    run_pipeline()
