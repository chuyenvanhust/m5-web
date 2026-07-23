"""
BenchmarkService — trigger + đọc kết quả benchmark.

=== Thay đổi (bỏ phần tune/train online) ===
- Bỏ toàn bộ Optuna tuning (get_best_params*, trigger_tuning, is_tuning_running,
  get_tuning_status) — không còn benchmark/tune_params.py.
- Bỏ trigger_train_offline_lgbm()/trigger_arima_benchmark() riêng lẻ — giờ
  chỉ còn 1 lệnh trigger_quick_benchmark() chạy benchmark/run_benchmark.py,
  script này tự chấm điểm CẢ 2 model (LightGBM pretrained + ARIMA tự train)
  trên 100 series đã chọn trong 1 lần chạy.
- Giữ nguyên phần storage benchmark (DuckDB vs SQLite) — không đổi.
"""
import os
import sys
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path

from backend.services.metrics_service import weighted_rmsse

_BASE = Path(__file__).resolve().parent.parent.parent


class BenchmarkService:
    def __init__(
        self,
        results_path="benchmark/results/benchmark_results.csv",
        storage_results_path="benchmark/results/storage_benchmark_results.csv",
    ):
        # Cho phép cả relative path (khi chạy từ m5-web/) lẫn absolute fallback
        self.results_path = self._resolve(results_path)
        self.storage_results_path = self._resolve(storage_results_path)

    @staticmethod
    def _resolve(rel_path: str) -> str:
        p = Path(rel_path)
        if p.exists():
            return str(p)
        alt = _BASE / rel_path
        return str(alt) if alt.exists() else str(p)

    def get_all_results(self):
        if not os.path.exists(self.results_path):
            return []
        df = pd.read_csv(self.results_path)
        return df.replace({np.nan: None}).to_dict(orient="records")

    def get_summary(self):
        """
        Tổng hợp trung bình MAE/RMSE/thời gian/CPU/RAM theo model.
        WRMSSE được đọc từ wrmsse_summary.csv (tính bởi SampledWRMSSE chuẩn Kaggle
        Level-12 — scale từ lịch sử train, weight = revenue 28 ngày cuối / tổng mẫu).
        Fallback về xấp xỉ cũ nếu file chưa tồn tại.
        """
        if not os.path.exists(self.results_path):
            return []
        df = pd.read_csv(self.results_path)
        if df.empty:
            return []

        if "status" in df.columns:
            df = df[df["status"] == "ok"]
        if df.empty:
            return []

        agg_cols = {
            "mae":              "mean",
            "rmse":             "mean",
            "train_time_sec":   "mean",
            "predict_time_sec": "mean",
            "cpu_user_sec":     "mean",
            "cpu_system_sec":   "mean",
            "peak_memory_mb":   "mean",
        }
        agg_cols = {k: v for k, v in agg_cols.items() if k in df.columns}

        summary_df = df.groupby("model_name").agg(agg_cols).reset_index()
        summary_df = summary_df.rename(columns={"model_name": "model"})

        for col in agg_cols.keys():
            summary_df[col] = summary_df[col].round(4)

        # ── WRMSSE: ưu tiên file chuẩn Kaggle từ SampledWRMSSE ────────────────
        wrmsse_csv = _BASE / "benchmark" / "results" / "wrmsse_summary.csv"
        if wrmsse_csv.exists():
            wrmsse_df = pd.read_csv(wrmsse_csv)
            wrmsse_map = dict(zip(wrmsse_df["model_name"], wrmsse_df["wrmsse"]))
            summary_df["wrmsse"] = summary_df["model"].map(wrmsse_map)
        else:
            # Fallback: xấp xỉ cũ dùng rmsse × weight trong benchmark_results.csv
            has_wrmsse_cols = "rmsse" in df.columns and "weight" in df.columns
            if has_wrmsse_cols:
                wrmsse_by_model = {}
                for model_name, group in df.groupby("model_name"):
                    rmsse_by_key = {i: v for i, v in enumerate(group["rmsse"])}
                    weight_by_key = {i: v for i, v in enumerate(group["weight"])}
                    wrmsse_by_model[model_name] = weighted_rmsse(rmsse_by_key, weight_by_key)
                summary_df["wrmsse"] = summary_df["model"].map(wrmsse_by_model)

        return summary_df.replace({np.nan: None}).to_dict(orient="records")

    def get_storage_results(self):
        """Kết quả so sánh storage engine (DuckDB vs SQLite)."""
        if not os.path.exists(self.storage_results_path):
            return []
        df = pd.read_csv(self.storage_results_path)
        return df.replace({np.nan: None}).to_dict(orient="records")

    def trigger_quick_benchmark(self, size: int = 100):
        """
        Chạy benchmark/run_benchmark.py ở tiến trình nền — chấm điểm LightGBM
        (pretrained, chỉ load + predict) và ARIMA (tự train mỗi series) trên
        số lượng series chỉ định (5, 100, 1000).
        """
        script_path = str(_BASE / "benchmark" / "run_benchmark.py")
        custom_env = os.environ.copy()
        custom_env["BENCHMARK_SIZE"] = str(size)
        subprocess.Popen([sys.executable, script_path], env=custom_env, cwd=str(_BASE))
        return {"status": "success", "message": f"Benchmark started in background (size={size})."}

    def trigger_storage_benchmark(self):
        subprocess.Popen(
            [sys.executable, "-m", "backend.services.storage_benchmark"],
            cwd=str(_BASE),
        )
        return {"status": "success", "message": "Storage benchmark started successfully."}
