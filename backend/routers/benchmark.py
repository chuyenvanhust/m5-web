"""
Router: /api/benchmark — kết quả & điều khiển Automation Testing.

- /results, /summary       : kết quả benchmark model (ARIMA vs LightGBM vs LSTM)
                              /summary nay có thêm cột "wrmsse" nếu benchmark_results.csv
                              đã được sinh bởi bản run_benchmark.py mới (có cột rmsse/weight).
- /run                     : kích hoạt automation test chạy nền (CLI script).
                              Body có thêm "param_mode": "manual" | "optimal".
- /storage                 : kết quả so sánh storage engine (DuckDB vs SQLite)
- /storage/run             : kích hoạt storage benchmark chạy nền
- /best-params             : kết quả Optuna tuning (tất cả model đã tune)
- /best-params/{model_id}  : kết quả Optuna tuning của 1 model
- /tune                    : kích hoạt Optuna tuning chạy nền (benchmark/tune_params.py)
"""
from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from backend.services.benchmark_service import BenchmarkService

router = APIRouter(prefix="/api/benchmark", tags=["Benchmark Engine"])
service = BenchmarkService()


class QuickBenchmarkRequest(BaseModel):
    quick: bool = True
    param_mode: str = "manual"   # "manual" | "optimal" — xem BenchmarkService.trigger_quick_benchmark


class TuningRequest(BaseModel):
    models: Optional[list[str]] = None   # None = tune tất cả model đã đăng ký
    n_trials: int = 20
    n_series: int = 10
    n_folds: int = 2


@router.get("/results")
def get_detailed_results():
    data = service.get_all_results()
    if not data:
        raise HTTPException(status_code=404, detail="Chưa có file dữ liệu. Hãy chạy Automation Test CLI trước.")
    return data


@router.get("/summary")
def get_aggregated_summary():
    data = service.get_summary()
    if not data:
        raise HTTPException(status_code=404, detail="Không tìm thấy bảng tổng hợp hiệu năng.")
    return data


@router.post("/run")
def trigger_benchmark(payload: QuickBenchmarkRequest):
    return service.trigger_quick_benchmark(quick=payload.quick, param_mode=payload.param_mode)


@router.post("/train-offline/lgbm")
def trigger_train_lgbm():
    return service.trigger_train_offline_lgbm()


@router.post("/run-arima")
def trigger_run_arima():
    return service.trigger_arima_benchmark()


@router.get("/storage")
def get_storage_results():
    data = service.get_storage_results()
    if not data:
        raise HTTPException(status_code=404, detail="Chưa có kết quả storage benchmark. Hãy chạy /api/benchmark/storage/run trước.")
    return data


@router.post("/storage/run")
def trigger_storage_benchmark():
    return service.trigger_storage_benchmark()


# ── Optuna hyperparameter tuning ────────────────────────────────────────────

@router.get("/best-params")
def get_all_best_params():
    data = service.get_best_params()
    if not data:
        raise HTTPException(
            status_code=404,
            detail="Chưa có tham số tối ưu nào. Hãy chạy POST /api/benchmark/tune trước.",
        )
    return data


@router.get("/best-params/{model_id}")
def get_best_params_for_model(model_id: str):
    entry = service.get_best_params_for_model(model_id)
    if not entry:
        raise HTTPException(
            status_code=404,
            detail=f"Chưa tune tham số tối ưu cho model '{model_id}'. "
                   f"Hãy chạy POST /api/benchmark/tune với model này trước.",
        )
    return entry


@router.get("/tune/status")
def get_tuning_status():
    """Trạng thái tiến trình Optuna tuning hiện tại — frontend poll endpoint
    này để biết có tiến trình nào đang chạy hay không (và model/tham số nào),
    dùng để khoá các nút "chạy tuning" tránh bấm chạy chồng lên nhau."""
    return service.get_tuning_status()


@router.post("/tune")
def trigger_tuning(payload: TuningRequest):
    try:
        return service.trigger_tuning(
            models=payload.models,
            n_trials=payload.n_trials,
            n_series=payload.n_series,
            n_folds=payload.n_folds,
        )
    except RuntimeError as e:
        # Đã có tiến trình tuning khác đang chạy — xem
        # BenchmarkService.trigger_tuning() / is_tuning_running().
        raise HTTPException(status_code=409, detail=str(e))