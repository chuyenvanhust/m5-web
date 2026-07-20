import os
import sys
import subprocess
import datetime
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

        # FIX (khóa chống chạy đồng thời): trước đây trigger_tuning() luôn
        # subprocess.Popen() vô điều kiện — nếu người dùng bấm nút tune 2
        # lần (vd 3 nút riêng cho arima/lgbm/lstm ở frontend) thì 2 tiến
        # trình Python chạy SONG SONG, tranh CPU với nhau VÀ có thể cùng
        # ghi đè benchmark/results/best_params.json (race condition — tiến
        # trình xong sau có thể ghi đè mất kết quả của tiến trình xong
        # trước, dù 2 model khác nhau, vì save_best_params() đọc-sửa-ghi
        # cả file mỗi lần). Lưu Popen handle + metadata ở đây để biết có
        # đang chạy hay không TRƯỚC KHI cho phép bắn tiến trình mới.
        self._tuning_proc: Optional[subprocess.Popen] = None
        self._tuning_meta: Optional[dict] = None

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

    def is_tuning_running(self) -> bool:
        """True nếu tiến trình tuning trước đó (nếu có) VẪN đang chạy —
        dùng poll() thay vì cờ boolean đơn thuần vì tiến trình có thể đã
        tự kết thúc (xong hoặc crash) mà không ai gọi lại để "unlock"."""
        if self._tuning_proc is None:
            return False
        return self._tuning_proc.poll() is None

    def get_tuning_status(self) -> dict:
        """
        Trạng thái tuning hiện tại — frontend poll endpoint này để biết có
        nên khoá 3 nút (arima/lgbm/lstm) hay không, và tiến trình nào đang
        chạy (nếu người dùng reload trang giữa chừng vẫn thấy đúng trạng
        thái, vì state lưu ở service — không mất khi refresh trang, chỉ mất
        khi RESTART backend).
        """
        if self.is_tuning_running():
            return {"running": True, **(self._tuning_meta or {})}

        # Tiến trình đã kết thúc (hoặc chưa từng chạy) — báo kết quả lần
        # chạy gần nhất 1 lần rồi dọn state, tránh giữ mãi "vừa xong" sau
        # khi frontend đã nhận biết.
        last_meta = self._tuning_meta
        self._tuning_proc = None
        self._tuning_meta = None
        return {"running": False, "last_run": last_meta}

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

    def trigger_train_offline_lgbm(self):
        script_path = str(_BASE / "benchmark" / "train_and_bench_lgbm.py")
        subprocess.Popen([sys.executable, script_path], cwd=str(_BASE))
        return {"status": "success", "message": "Bắt đầu train offline và benchmark cho LightGBM."}
        
    def trigger_arima_benchmark(self):
        script_path = str(_BASE / "benchmark" / "run_benchmark.py")
        custom_env = os.environ.copy()
        custom_env["BENCHMARK_MODE"] = "QUICK"
        custom_env["BENCHMARK_MODELS"] = "arima"
        subprocess.Popen([sys.executable, script_path], env=custom_env, cwd=str(_BASE))
        return {"status": "success", "message": "Bắt đầu benchmark cho ARIMA."}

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
        quả vào benchmark/results/best_params.json khi xong.

        FIX: từ chối chạy nếu đã có 1 tiến trình tuning khác đang chạy
        (xem is_tuning_running()) — trả lỗi rõ ràng thay vì âm thầm bắn
        thêm 1 tiến trình song song (vd người dùng bấm liên tiếp cả 3 nút
        arima/lgbm/lstm ở frontend)."""
        if self.is_tuning_running():
            running_models = (self._tuning_meta or {}).get("models") or "tất cả model"
            raise RuntimeError(
                f"Đã có 1 tiến trình Optuna tuning đang chạy ({running_models}) — "
                f"vui lòng đợi hoàn tất (xem GET /api/benchmark/tune/status) "
                f"trước khi chạy tiếp."
            )

        script_path = str(_BASE / "benchmark" / "tune_params.py")
        custom_env = os.environ.copy()
        if models:
            custom_env["TUNE_MODELS"] = ",".join(models)
        custom_env["TUNE_N_TRIALS"] = str(n_trials)
        custom_env["TUNE_N_SERIES"] = str(n_series)
        custom_env["TUNE_N_FOLDS"] = str(n_folds)

        proc = subprocess.Popen([sys.executable, script_path], env=custom_env, cwd=str(_BASE))
        self._tuning_proc = proc
        self._tuning_meta = {
            "models":     models or ["arima", "lgbm", "lstm"],
            "n_trials":   n_trials,
            "n_series":   n_series,
            "n_folds":    n_folds,
            "pid":        proc.pid,
            "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        return {
            "status": "success",
            "message": "Optuna tuning started successfully (background). "
                       "Kiểm tra kết quả qua GET /api/benchmark/best-params, "
                       "hoặc GET /api/benchmark/tune/status để theo dõi tiến trình.",
            **self._tuning_meta,
        }