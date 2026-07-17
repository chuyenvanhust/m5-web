"""
Router: /api/benchmark — kết quả & điều khiển Automation Testing.

- /results, /summary : kết quả benchmark model (ARIMA vs LightGBM vs LSTM)
- /run                : kích hoạt automation test chạy nền (CLI script)
- /storage            : kết quả so sánh storage engine (DuckDB vs SQLite)
- /storage/run        : kích hoạt storage benchmark chạy nền
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from backend.services.benchmark_service import BenchmarkService

router = APIRouter(prefix="/api/benchmark", tags=["Benchmark Engine"])
service = BenchmarkService()


class QuickBenchmarkRequest(BaseModel):
    quick: bool = True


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
    return service.trigger_quick_benchmark(quick=payload.quick)


@router.get("/storage")
def get_storage_results():
    data = service.get_storage_results()
    if not data:
        raise HTTPException(status_code=404, detail="Chưa có kết quả storage benchmark. Hãy chạy /api/benchmark/storage/run trước.")
    return data


@router.post("/storage/run")
def trigger_storage_benchmark():
    return service.trigger_storage_benchmark()
