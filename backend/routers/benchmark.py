"""
Router: /api/benchmark — kết quả & điều khiển benchmark.

- /results, /summary       : kết quả benchmark model (LightGBM pretrained vs ARIMA)
                              trên 100 series đã chọn.
- /run                     : kích hoạt benchmark chạy nền (benchmark/run_benchmark.py).
                              Body: {"size": 5} → 5 series demo nhanh;
                              {"size": 100} → 100 series;
                              {"size": 1000} → 1000 series.
- /storage                 : kết quả so sánh storage engine (DuckDB vs SQLite)
- /storage/run             : kích hoạt storage benchmark chạy nền

(Đã bỏ toàn bộ endpoint liên quan Optuna tuning / train-offline — app không
còn tự train model nào trong tiến trình chạy nữa; LightGBM dùng model
pretrained đăng ký qua models/pretrained/register_model.py.)
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from backend.services.benchmark_service import BenchmarkService

router = APIRouter(prefix="/api/benchmark", tags=["Benchmark Engine"])
service = BenchmarkService()


class BenchmarkRequest(BaseModel):
    size: int = 100


@router.get("/results")
def get_detailed_results():
    data = service.get_all_results()
    if not data:
        raise HTTPException(status_code=404, detail="Chưa có kết quả. Hãy chạy POST /api/benchmark/run trước.")
    return data


@router.get("/summary")
def get_aggregated_summary():
    data = service.get_summary()
    if not data:
        raise HTTPException(status_code=404, detail="Không tìm thấy bảng tổng hợp hiệu năng.")
    return data


@router.post("/run")
def trigger_benchmark(payload: BenchmarkRequest):
    return service.trigger_quick_benchmark(size=payload.size)


@router.get("/storage")
def get_storage_results():
    data = service.get_storage_results()
    if not data:
        raise HTTPException(status_code=404, detail="Chưa có kết quả storage benchmark. Hãy chạy /api/benchmark/storage/run trước.")
    return data


@router.post("/storage/run")
def trigger_storage_benchmark():
    return service.trigger_storage_benchmark()
