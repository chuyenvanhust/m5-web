import time
import pandas as pd
from backend.services.storage.duckdb_storage import DuckDBStorage
from backend.services.storage.sqlite_storage import SQLiteStorage

def run_layer_comparison():
    print("⏳ Khởi động module Storage Engine Benchmark...")
    logs = []

    # 1. Đo lường Setup Time
    t0 = time.perf_counter()
    duck_engine = DuckDBStorage()
    duck_engine.connect()
    t_duck_setup = time.perf_counter() - t0

    t0 = time.perf_counter()
    sqlite_engine = SQLiteStorage()
    sqlite_engine.connect()
    t_sqlite_setup = time.perf_counter() - t0
    logs.append({"task": "Setup / Init Database", "duckdb_sec": round(t_duck_setup, 4), "sqlite_sec": round(t_sqlite_setup, 4)})

    # 2. Đo lường Single Line Fetch
    t0 = time.perf_counter()
    duck_engine.get_series("FOODS_3_001", "CA_1")
    t_duck_q1 = time.perf_counter() - t0

    t0 = time.perf_counter()
    sqlite_engine.get_series("FOODS_3_001", "CA_1")
    t_sqlite_q1 = time.perf_counter() - t0
    logs.append({"task": "Get Single Series Lookup", "duckdb_sec": round(t_duck_q1, 4), "sqlite_sec": round(t_sqlite_q1, 4)})

    # 3. Đo lường Aggregation Time
    t0 = time.perf_counter()
    duck_engine.get_aggregated_sales("CA_1")
    t_duck_q2 = time.perf_counter() - t0

    t0 = time.perf_counter()
    sqlite_engine.get_aggregated_sales("CA_1")
    t_sqlite_q2 = time.perf_counter() - t0
    logs.append({"task": "Aggregate Sales (GROUP BY)", "duckdb_sec": round(t_duck_q2, 4), "sqlite_sec": round(t_sqlite_q2, 4)})

    duck_engine.close()
    sqlite_engine.close()

    output_df = pd.DataFrame(logs)
    output_df.to_csv("storage_benchmark_results.csv", index=False)
    print("📊 KẾT QUẢ SO SÁNH ENGINE TRUY VẤN:")
    print(output_df.to_string())

if __name__ == "__main__":
    run_layer_comparison()