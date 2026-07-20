import os
import sys
import subprocess
import time
from pathlib import Path

_BASE = Path(__file__).resolve().parent.parent

def main():
    print("=== BƯỚC 1: OFFLINE TRAINING CHO LIGHTGBM ===")
    t0 = time.time()
    
    # 1. Chạy train_store_models.py
    train_env = os.environ.copy()
    train_proc = subprocess.run(
        [sys.executable, "-m", "benchmark.train_store_models", "--stores", "ALL", "--horizon", "14"],
        cwd=str(_BASE),
        env=train_env,
        capture_output=True,
        text=True
    )
    
    # In output ra console (nếu chạy nền, sẽ lưu vào log của BenchmarkService)
    print(train_proc.stdout)
    if train_proc.returncode != 0:
        print(f"LỖI TRAIN OFFLINE:\n{train_proc.stderr}", file=sys.stderr)
        sys.exit(train_proc.returncode)
        
    print(f"=== BƯỚC 1 HOÀN TẤT ({time.time() - t0:.1f}s) ===\n")
    
    print("=== BƯỚC 2: ĐÁNH GIÁ BENCHMARK (LightGBM) ===")
    t1 = time.time()
    
    # 2. Chạy run_benchmark.py CHỈ cho lgbm
    bench_env = os.environ.copy()
    bench_env["BENCHMARK_MODE"] = "QUICK"
    bench_env["BENCHMARK_PARAM_MODE"] = "optimal"  # Đánh giá với bộ tham số tốt nhất
    bench_env["BENCHMARK_MODELS"] = "lgbm"  # Chỉ đánh giá LightGBM
    
    bench_proc = subprocess.run(
        [sys.executable, "-m", "benchmark.run_benchmark"],
        cwd=str(_BASE),
        env=bench_env,
        capture_output=True,
        text=True
    )
    
    print(bench_proc.stdout)
    if bench_proc.returncode != 0:
        print(f"LỖI BENCHMARK:\n{bench_proc.stderr}", file=sys.stderr)
        sys.exit(bench_proc.returncode)
        
    print(f"=== BƯỚC 2 HOÀN TẤT ({time.time() - t1:.1f}s) ===\n")
    print("=== TẤT CẢ HOÀN TẤT ===")

if __name__ == "__main__":
    main()
