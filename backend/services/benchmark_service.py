import os
import sys
import subprocess
import pandas as pd
import numpy as np
from pathlib import Path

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
        if not os.path.exists(self.results_path):
            return []
        df = pd.read_csv(self.results_path)
        if df.empty:
            return []

        # Chỉ tổng hợp các run thành công — bỏ qua row lỗi (status != "ok")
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

        return summary_df.replace({np.nan: None}).to_dict(orient="records")

    def get_storage_results(self):
        """Kết quả so sánh storage engine (DuckDB vs SQLite) — phần NoSQL/SQL
        optimization theo đặc tả."""
        if not os.path.exists(self.storage_results_path):
            return []
        df = pd.read_csv(self.storage_results_path)
        return df.replace({np.nan: None}).to_dict(orient="records")

    def trigger_quick_benchmark(self, quick: bool = True):
        script_path = str(_BASE / "benchmark" / "run_benchmark.py")
        custom_env = os.environ.copy()
        custom_env["BENCHMARK_MODE"] = "QUICK" if quick else "FULL"

        subprocess.Popen([sys.executable, script_path], env=custom_env, cwd=str(_BASE))
        return {"status": "success", "message": "Background sub-pipeline started successfully."}

    def trigger_storage_benchmark(self):
        subprocess.Popen(
            [sys.executable, "-m", "backend.services.storage_benchmark"],
            cwd=str(_BASE),
        )
        return {"status": "success", "message": "Storage benchmark started successfully."}
