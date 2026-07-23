"""
So sánh hiệu năng truy vấn giữa DuckDB (columnar, đọc thẳng Parquet)
và SQLite (row-based, B-tree index) trên TOÀN BỘ 59M rows — công bằng,
không giới hạn tập mẫu.

Tác vụ đo:
  1. Setup / Init — thời gian khởi tạo engine + nạp data
  2. Single Series Lookup — truy vấn 1 cặp (item_id, store_id) ~1941 rows
  3. Aggregate Sales GROUP BY date — tổng sales theo ngày cho 1 store (~3049 series)
  4. Full-Dataset Aggregation — AVG + COUNT trên toàn bộ 59M rows, GROUP BY store_id
  5. Multi-Store Scan — WHERE store_id IN (3 stores), tính mean sales

Output: benchmark/results/storage_benchmark_results.csv
"""
import sys
import time
from pathlib import Path
import pandas as pd
from backend.services.storage.duckdb_storage import DuckDBStorage
from backend.services.storage.sqlite_storage import SQLiteStorage

_BASE = Path(__file__).resolve().parent.parent.parent
PARQUET_PATH = str(_BASE / "m5-pipeline" / "data" / "processed" / "sales_clean.parquet")


def _measure(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return round(time.perf_counter() - t0, 4)


def run_layer_comparison():
    print("⏳ Khởi động Storage Engine Benchmark trên toàn bộ 59M rows...")
    print("   (SQLite cần nạp toàn bộ data vào RAM — có thể mất vài phút)")

    logs = []

    # ── 1. Setup ──────────────────────────────────────────────────────────────
    duck = DuckDBStorage(parquet_path=PARQUET_PATH)
    sqlt = SQLiteStorage(parquet_path=PARQUET_PATH)

    t_duck_setup = _measure(duck.connect)
    print(f"  ✓ DuckDB setup: {t_duck_setup}s")

    t_sqlt_setup = _measure(sqlt.connect)
    print(f"  ✓ SQLite setup: {t_sqlt_setup}s")

    logs.append({
        "task":       "1. Setup / Init Database (full 59M rows)",
        "duckdb_sec": t_duck_setup,
        "sqlite_sec": t_sqlt_setup,
    })

    # ── 2. Single Series Lookup ───────────────────────────────────────────────
    logs.append({
        "task":       "2. Single Series Lookup (item+store index, ~1941 rows)",
        "duckdb_sec": _measure(lambda: duck.get_series("FOODS_3_001", "CA_1")),
        "sqlite_sec": _measure(lambda: sqlt.get_series("FOODS_3_001", "CA_1")),
    })
    print(f"  ✓ Single series done")

    # ── 3. Aggregate Sales GROUP BY date (1 store) ────────────────────────────
    logs.append({
        "task":       "3. Aggregate Sales GROUP BY date (1 store, ~3049 series)",
        "duckdb_sec": _measure(lambda: duck.get_aggregated_sales("CA_1")),
        "sqlite_sec": _measure(lambda: sqlt.get_aggregated_sales("CA_1")),
    })
    print(f"  ✓ GROUP BY date done")

    # ── 4. Full-Dataset Aggregation GROUP BY store_id (toàn bộ 59M rows) ─────
    full_q = "SELECT store_id, COUNT(*) as cnt, AVG(sales) as avg_sales FROM {tbl} GROUP BY store_id ORDER BY store_id"

    t_duck_full = _measure(lambda: duck.conn.execute(
        full_q.replace("{tbl}", "v_sales")
    ).df())

    t_sqlt_full = _measure(lambda: pd.read_sql_query(
        full_q.replace("{tbl}", "sales_table"), sqlt.conn
    ))

    logs.append({
        "task":       "4. Full Aggregation GROUP BY store_id (toàn bộ 59M rows)",
        "duckdb_sec": t_duck_full,
        "sqlite_sec": t_sqlt_full,
    })
    print(f"  ✓ Full aggregation done")

    # ── 5. Multi-Store Scan ───────────────────────────────────────────────────
    multi_q = "SELECT item_id, AVG(sales) as avg FROM {tbl} WHERE store_id IN ('CA_1','TX_1','WI_1') GROUP BY item_id"

    t_duck_multi = _measure(lambda: duck.conn.execute(
        multi_q.replace("{tbl}", "v_sales")
    ).df())

    t_sqlt_multi = _measure(lambda: pd.read_sql_query(
        multi_q.replace("{tbl}", "sales_table"), sqlt.conn
    ))

    logs.append({
        "task":       "5. Multi-Store Scan AVG (3 stores, GROUP BY item_id)",
        "duckdb_sec": t_duck_multi,
        "sqlite_sec": t_sqlt_multi,
    })
    print(f"  ✓ Multi-store scan done")

    duck.close()
    sqlt.close()

    # ── Output ────────────────────────────────────────────────────────────────
    output_df = pd.DataFrame(logs)
    output_dir = _BASE / "benchmark" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_dir / "storage_benchmark_results.csv", index=False)

    print("\n📊 KẾT QUẢ SO SÁNH ENGINE TRUY VẤN (59M rows):")
    print(output_df.to_string(index=False))
    return output_df


if __name__ == "__main__":
    run_layer_comparison()