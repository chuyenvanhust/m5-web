from pathlib import Path
import sqlite3
import pandas as pd
import duckdb
from backend.services.storage.base_storage import BaseStorage

_DEFAULT_PARQUET = str(
    Path(__file__).resolve().parent.parent.parent.parent
    / "m5-pipeline" / "data" / "processed" / "sales_clean.parquet"
)

class SQLiteStorage(BaseStorage):
    def __init__(self, parquet_path=_DEFAULT_PARQUET):
        self.parquet_path = parquet_path
        self.conn = None

    def connect(self) -> None:
        if self.conn is None:
            self.conn = sqlite3.connect(":memory:")
            # Nạp nhanh một tập mẫu nhỏ thông qua DuckDB để làm công cụ đối chứng truy vấn
            ctx = duckdb.connect()
            sample_df = ctx.execute(f"SELECT date, item_id, store_id, sales FROM read_parquet('{self.parquet_path}')").df()
            sample_df.to_sql("sales_table", self.conn, if_exists="replace", index=False)
            
            cursor = self.conn.cursor()
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_lookup ON sales_table (item_id, store_id)")
            self.conn.commit()

    def close(self) -> None:
        if self.conn:
            self.conn.close()
            self.conn = None

    def get_series(self, item_id: str, store_id: str) -> pd.DataFrame:
        query = "SELECT date, sales FROM sales_table WHERE item_id = ? AND store_id = ? ORDER BY date ASC"
        return pd.read_sql_query(query, self.conn, params=[item_id, store_id])

    def get_aggregated_sales(self, store_id: str) -> pd.DataFrame:
        query = "SELECT date, SUM(sales) as sales FROM sales_table WHERE store_id = ? GROUP BY date ORDER BY date ASC"
        return pd.read_sql_query(query, self.conn, params=[store_id])