import os
import sys
import subprocess
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

from backend.services.metrics_service import weighted_rmsse
from backend.services.tuning_service import load_all_best_params, load_best_entry_for_model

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
        Tổng hợp trung bình MAE/RMSE/thời gian/CPU/RAM theo model — GIỮ
        NGUYÊN logic cũ — và THÊM WRMSSE (trung bình RMSSE có trọng số
        doanh thu, xem metrics_service.weighted_rmsse) nếu file kết quả có
        cột "rmsse" và "weight" (ghi bởi benchmark/run_benchmark.py bản mới).
        """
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

        # ── WRMSSE — cần cột rmsse + weight (mỗi dòng = 1 series×fold×model) ──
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
        """Kết quả so sánh storage engine (DuckDB vs SQLite) — phần NoSQL/SQL
        optimization theo đặc tả."""
        if not os.path.exists(self.storage_results_path):
            return []
        df = pd.read_csv(self.storage_results_path)
        return df.replace({np.nan: None}).to_dict(orient="records")

    def trigger_quick_benchmark(self, quick: bool = True, param_mode: str = "manual"):
        """
        param_mode:
          - "manual"  (mặc định, KHÔNG đổi hành vi cũ) — mỗi model chạy với
            tham số mặc định (DEFAULT_PARAMS) như trước giờ.
          - "optimal" — mỗi model chạy với bộ tham số tối ưu đã tune bằng
            Optuna (benchmark/tune_params.py). Model chưa được tune sẽ tự
            fallback về tham số mặc định (xem run_benchmark.py).
        """
        script_path = str(_BASE / "benchmark" / "run_benchmark.py")
        custom_env = os.environ.copy()
        custom_env["BENCHMARK_MODE"] = "QUICK" if quick else "FULL"
        custom_env["BENCHMARK_PARAM_MODE"] = param_mode

        subprocess.Popen([sys.executable, script_path], env=custom_env, cwd=str(_BASE))
        return {"status": "success", "message": "Background sub-pipeline started successfully."}

    def trigger_storage_benchmark(self):
        subprocess.Popen(
            [sys.executable, "-m", "backend.services.storage_benchmark"],
            cwd=str(_BASE),
        )
        return {"status": "success", "message": "Storage benchmark started successfully."}

    # ── Optuna hyperparameter tuning ────────────────────────────────────────

    def get_best_params(self) -> dict:
        """Trả về best_params.json đầy đủ (tất cả model đã tune)."""
        return load_all_best_params()

    def get_best_params_for_model(self, model_id: str) -> Optional[dict]:
        return load_best_entry_for_model(model_id)

    def trigger_tuning(
        self,
        models: Optional[list[str]] = None,
        n_trials: int = 20,
        n_series: int = 10,
        n_folds: int = 2,
    ):
        """Chạy benchmark/tune_params.py (Optuna) ở tiến trình nền, ghi kết
        quả vào benchmark/results/best_params.json khi xong."""
        script_path = str(_BASE / "benchmark" / "tune_params.py")
        custom_env = os.environ.copy()
        if models:
            custom_env["TUNE_MODELS"] = ",".join(models)
        custom_env["TUNE_N_TRIALS"] = str(n_trials)
        custom_env["TUNE_N_SERIES"] = str(n_series)
        custom_env["TUNE_N_FOLDS"] = str(n_folds)

        subprocess.Popen([sys.executable, script_path], env=custom_env, cwd=str(_BASE))
        return {
            "status": "success",
            "message": "Optuna tuning started successfully (background). "
                       "Kiểm tra kết quả qua GET /api/benchmark/best-params.",
        }