"""
DataService — Đọc sales_clean.parquet thông qua DuckDB nhúng (In-memory Engine).
Tận dụng tính năng Filter / Projection Pushdown để tối ưu hóa hiệu năng truy vấn trên 59M dòng.

=== Thay đổi mới: get_series_weights_batch() ===
Thêm để phục vụ WRMSSE (xem backend/services/metrics_service.py). Tính
trọng số doanh thu (sales * sell_price) của từng series trong 28 ngày cuối
trước 1 mốc train_end, SO VỚI TOÀN BỘ doanh thu công ty (toàn dataset)
cùng kỳ — đúng tinh thần trọng số Level-12 của M5 gốc. Dùng 1 query
GROUP BY cho tập series + 1 query SUM tổng, tránh N+1 query khi benchmark
chạy hàng trăm series.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import logging
import duckdb
import threading

logger = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent.parent
PARQUET_PATH = _BASE / "m5-pipeline" / "data" / "processed" / "sales_clean.parquet"


class DataService:
    """
    Singleton-style service — Khởi tạo kết nối DuckDB một lần, tái sử dụng xuyên suốt.
    _lock serialize mọi truy vấn để tránh race condition khi FastAPI threadpool
    chạy nhiều sync endpoint đồng thời trên cùng một connection.
    """

    _instance: Optional["DataService"] = None
    _conn: Optional[duckdb.DuckDBPyConnection] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _load(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            with self._lock:
                if self._conn is None:
                    if not PARQUET_PATH.exists():
                        raise FileNotFoundError(
                            f"Không tìm thấy sales_clean.parquet tại: {PARQUET_PATH}\n"
                            "Hãy chạy m5-pipeline trước: python main.py --step all"
                        )
                    logger.info(f"Khởi tạo DuckDB kết nối Parquet: {PARQUET_PATH}")
                    self._conn = duckdb.connect(database=":memory:")
                    self._conn.execute(
                        f"CREATE VIEW IF NOT EXISTS sales AS "
                        f"SELECT * FROM read_parquet('{PARQUET_PATH}')"
                    )
        return self._conn

    def _execute(self, query: str, params: list = None):
        """Wrapper serialize mọi truy vấn DuckDB qua lock — thread-safe."""
        conn = self._load()
        with self._lock:
            return conn.execute(query, params) if params is not None else conn.execute(query)

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_series(
        self,
        item_id: str,
        store_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        query = "SELECT * FROM sales WHERE item_id = ? AND store_id = ?"
        params = [item_id, store_id]

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date < ?"
            params.append(end_date)

        query += " ORDER BY date ASC"

        series = self._execute(query, params).df()
        if not series.empty:
            series["date"] = pd.to_datetime(series["date"])
        return series.reset_index(drop=True)

    def get_all_pairs(self) -> pd.DataFrame:
        query = "SELECT DISTINCT item_id, store_id FROM sales ORDER BY item_id ASC, store_id ASC"
        return self._execute(query).df()

    def get_items(self) -> List[str]:
        res = self._execute(
            "SELECT DISTINCT item_id FROM sales ORDER BY item_id ASC"
        ).fetchall()
        return [row[0] for row in res]

    def get_stores(self) -> List[str]:
        res = self._execute(
            "SELECT DISTINCT store_id FROM sales ORDER BY store_id ASC"
        ).fetchall()
        return [row[0] for row in res]

    def get_stores_for_item(self, item_id: str) -> List[str]:
        res = self._execute(
            "SELECT DISTINCT store_id FROM sales WHERE item_id = ? ORDER BY store_id ASC",
            [item_id],
        ).fetchall()
        return [row[0] for row in res]

    def get_series_stats(self, item_id: str, store_id: str) -> Dict[str, Any]:
        query = """
            SELECT
                COUNT(*)  AS total_days,
                MIN(date) AS start_date,
                MAX(date) AS end_date,
                AVG(sales) AS mean_sales,
                STDDEV(sales) AS std_sales,
                MAX(sales)  AS max_sales,
                AVG(CASE WHEN sales = 0 THEN 1.0 ELSE 0.0 END) AS zero_ratio
            FROM sales
            WHERE item_id = ? AND store_id = ?
        """
        res = self._execute(query, [item_id, store_id]).fetchone()

        if not res or res[0] == 0:
            return {}

        total_days, start_dt, end_dt, mean_s, std_s, max_s, zero_rat = res

        start_str = start_dt.strftime("%Y-%m-%d") if hasattr(start_dt, "strftime") else str(start_dt)[:10]
        end_str   = end_dt.strftime("%Y-%m-%d")   if hasattr(end_dt,   "strftime") else str(end_dt)[:10]
        zero_rat  = float(zero_rat) if zero_rat is not None else 0.0

        return {
            "item_id":    item_id,
            "store_id":   store_id,
            "total_days": total_days,
            "date_range": {"start": start_str, "end": end_str},
            "mean_sales": round(float(mean_s), 4) if mean_s is not None else 0.0,
            "std_sales":  round(float(std_s),  4) if std_s  is not None else 0.0,
            "max_sales":  round(float(max_s),  4) if max_s  is not None else 0.0,
            "zero_ratio": round(zero_rat, 4),
            "demand_type": "intermittent" if zero_rat >= 0.3 else "regular",
        }

    def search_series(
        self,
        item_id_prefix: str = "",
        store_id: str = "",
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        query = "SELECT DISTINCT item_id, store_id FROM sales WHERE 1=1"
        params: list = []

        if item_id_prefix:
            query += " AND UPPER(item_id) LIKE ?"
            params.append(f"{item_id_prefix.upper()}%")
        if store_id:
            query += " AND store_id = ?"
            params.append(store_id)

        query += " LIMIT ?"
        params.append(limit)

        return self._execute(query, params).df().to_dict("records")

    def get_date_range(self) -> Dict[str, str]:
        res = self._execute("SELECT MIN(date), MAX(date) FROM sales").fetchone()

        if not res:
            return {"start": "", "end": ""}

        start_dt, end_dt = res
        return {
            "start": start_dt.strftime("%Y-%m-%d") if hasattr(start_dt, "strftime") else str(start_dt)[:10],
            "end":   end_dt.strftime("%Y-%m-%d")   if hasattr(end_dt,   "strftime") else str(end_dt)[:10],
        }

    # ── v6: Store-Level data loading ──────────────────────────────────────────

    def get_store_data(
        self,
        store_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Load TOÀN BỘ dữ liệu của 1 store (~3,000 items × ~1,900 ngày = ~6M dòng).
        Tiện ích chung nếu cần export dữ liệu store để train pretrained model
        ở nơi khác (vd Kaggle Notebook) — app này không tự train nữa.

        Trả về DataFrame đầy đủ (tất cả items trong store), đã sort theo
        item_id + date — sẵn sàng cho LgbmForecaster.fit() với _global_mode=True.
        """
        query = "SELECT * FROM sales WHERE store_id = ?"
        params: list = [store_id]

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)

        query += " ORDER BY item_id ASC, date ASC"

        df = self._execute(query, params).df()
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
        return df.reset_index(drop=True)

    def get_all_store_ids(self) -> List[str]:
        """Trả về danh sách tất cả store_id."""
        return self.get_stores()

    # ── WRMSSE support ────────────────────────────────────────────────────────

    def get_series_weights_batch(
        self,
        pairs: List[Tuple[str, str]],
        train_end: str,
        window: int = 28,
    ) -> Dict[Tuple[str, str], float]:
        """
        Tính trọng số WRMSSE cho từng cặp (item_id, store_id) trong `pairs`:

            weight_i = revenue_i / total_revenue_toan_dataset

        trong đó revenue = SUM(sales * sell_price) trong `window` ngày cuối
        cùng TRƯỚC train_end (không bao gồm train_end + 1 trở đi — tránh lộ
        thông tin tương lai). `total_revenue_toan_dataset` là tổng doanh thu
        của TẤT CẢ series trong cùng cửa sổ thời gian đó (không chỉ trong
        `pairs`) — đúng tinh thần trọng số Level-12 gốc của M5, KHÔNG phải
        tỷ trọng nội bộ trong tập mẫu.

        Trả về {}: nếu `pairs` rỗng.
        Trả về weight=0.0 cho các cặp không có dữ liệu/doanh thu trong window.
        """
        if not pairs:
            return {}

        start_date = (
            pd.Timestamp(train_end) - pd.Timedelta(days=window)
        ).strftime("%Y-%m-%d")

        # ── Doanh thu riêng từng series trong `pairs` ───────────────────────
        conditions = " OR ".join(["(item_id = ? AND store_id = ?)"] * len(pairs))
        pair_params: list = []
        for item_id, store_id in pairs:
            pair_params.extend([item_id, store_id])

        series_query = f"""
            SELECT item_id, store_id,
                   SUM(sales * COALESCE(sell_price, 0)) AS revenue
            FROM sales
            WHERE date > ? AND date <= ?
              AND ({conditions})
            GROUP BY item_id, store_id
        """
        series_params = [start_date, train_end] + pair_params
        series_df = self._execute(series_query, series_params).df()

        # ── Tổng doanh thu TOÀN BỘ dataset cùng cửa sổ thời gian (mẫu số) ───
        total_query = """
            SELECT SUM(sales * COALESCE(sell_price, 0)) AS total_revenue
            FROM sales WHERE date > ? AND date <= ?
        """
        total_row = self._execute(total_query, [start_date, train_end]).fetchone()
        total_revenue = float(total_row[0]) if total_row and total_row[0] else 0.0

        weights: Dict[Tuple[str, str], float] = {}
        for _, row in series_df.iterrows():
            key = (row["item_id"], row["store_id"])
            revenue = float(row["revenue"]) if row["revenue"] is not None else 0.0
            weights[key] = (revenue / total_revenue) if total_revenue > 0 else 0.0

        # Đảm bảo mọi pair đều có key (kể cả không tìm thấy doanh thu → 0.0)
        for pair in pairs:
            weights.setdefault(pair, 0.0)

        return weights


# Singleton instance toàn cục
_data_service: Optional[DataService] = None


def get_data_service() -> DataService:
    global _data_service
    if _data_service is None:
        _data_service = DataService()
    return _data_service