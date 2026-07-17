from pathlib import Path
import duckdb
import pandas as pd
from backend.services.storage.base_storage import BaseStorage

_DEFAULT_PARQUET = str(
    Path(__file__).resolve().parent.parent.parent.parent
    / "m5-pipeline" / "data" / "processed" / "sales_clean.parquet"
)

class DuckDBStorage(BaseStorage):
    def __init__(self, parquet_path=_DEFAULT_PARQUET):
        self.parquet_path = parquet_path
        self.conn = None

    def connect(self) -> None:
        if self.conn is None:
            self.conn = duckdb.connect(database=':memory:')
            self.conn.execute(f"CREATE VIEW IF NOT EXISTS v_sales AS SELECT * FROM read_parquet('{self.parquet_path}')")

    def close(self) -> None:
        if self.conn:
            self.conn.close()
            self.conn = None

    def get_series(self, item_id: str, store_id: str) -> pd.DataFrame:
        query = "SELECT date, sales FROM v_sales WHERE item_id = ? AND store_id = ? ORDER BY date ASC"
        return self.conn.execute(query, [item_id, store_id]).df()

    def get_aggregated_sales(self, store_id: str) -> pd.DataFrame:
        query = "SELECT date, SUM(sales) as sales FROM v_sales WHERE store_id = ? GROUP BY date ORDER BY date ASC"
        return self.conn.execute(query, [store_id]).df()