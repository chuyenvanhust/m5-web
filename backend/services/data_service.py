"""
DataService — Đọc sales_clean.parquet thông qua DuckDB nhúng (In-memory Engine).
Tận dụng tính năng Filter / Projection Pushdown để tối ưu hóa hiệu năng truy vấn trên 59M dòng.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
import logging
import duckdb

logger = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent.parent
# Cấu trúc thư mục: m5-web/backend/services/data_service.py -> dịch chuyển 3 cấp về m5-web/
PARQUET_PATH = _BASE / "m5-pipeline" / "data" / "processed" / "sales_clean.parquet"


class DataService:
    """
    Singleton-style service — Khởi tạo kết nối cơ sở dữ liệu DuckDB một lần duy nhất,
    tái sử dụng xuyên suốt vòng đời của các HTTP requests.
    """

    _instance: Optional["DataService"] = None
    _conn: Optional[duckdb.DuckDBPyConnection] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _load(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            if not PARQUET_PATH.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy sales_clean.parquet tại: {PARQUET_PATH}\n"
                    "Hãy chạy m5-pipeline trước: python main.py --step all"
                )
            logger.info(f"Khởi tạo DuckDB Engine kết nối trực tiếp file Parquet: {PARQUET_PATH}")
            
            # Kết nối in-memory database nhúng của DuckDB
            self._conn = duckdb.connect(database=':memory:')
            
            # Tạo một View ảo ánh xạ thẳng vào file Parquet. 
            # Dữ liệu chỉ được quét theo phân vùng (Filter Pushdown) khi có câu lệnh SQL thực thi.
            self._conn.execute(f"CREATE VIEW IF NOT EXISTS sales AS SELECT * FROM read_parquet('{PARQUET_PATH}')")
        return self._conn

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_series(
        self,
        item_id: str,
        store_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Lấy time series của 1 cặp (item_id, store_id).
        Trả về Pandas DataFrame cấu trúc dữ liệu nguyên bản để tương thích với các model training.
        """
        conn = self._load()
        
        query = "SELECT * FROM sales WHERE item_id = ? AND store_id = ?"
        params = [item_id, store_id]
        
        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date < ?"
            params.append(end_date)
            
        query += " ORDER BY date ASC"
        
        series = conn.execute(query, params).df()
        if not series.empty:
            series["date"] = pd.to_datetime(series["date"])
        return series.reset_index(drop=True)

    def get_all_pairs(self) -> pd.DataFrame:
        """
        Trả về DataFrame chứa tất cả cặp (item_id, store_id) duy nhất.
        """
        conn = self._load()
        query = "SELECT DISTINCT item_id, store_id FROM sales ORDER BY item_id ASC, store_id ASC"
        return conn.execute(query).df()

    def get_items(self) -> List[str]:
        """
        Lấy danh sách tất cả mã sản phẩm duy nhất (sorted).
        """
        conn = self._load()
        query = "SELECT DISTINCT item_id FROM sales ORDER BY item_id ASC"
        res = conn.execute(query).fetchall()
        return [row[0] for row in res]

    def get_stores(self) -> List[str]:
        """
        Lấy danh sách tất cả mã cửa hàng duy nhất (sorted).
        """
        conn = self._load()
        query = "SELECT DISTINCT store_id FROM sales ORDER BY store_id ASC"
        res = conn.execute(query).fetchall()
        return [row[0] for row in res]

    def get_stores_for_item(self, item_id: str) -> List[str]:
        """
        Lấy danh sách các cửa hàng có bán mã sản phẩm được chỉ định.
        """
        conn = self._load()
        query = "SELECT DISTINCT store_id FROM sales WHERE item_id = ? ORDER BY store_id ASC"
        res = conn.execute(query, [item_id]).fetchall()
        return [row[0] for row in res]

    def get_series_stats(self, item_id: str, store_id: str) -> Dict[str, Any]:
        """
        Trả về thống kê mô tả nhanh của 1 series phục vụ hiển thị Insights trên giao diện UI.
        """
        conn = self._load()
        
        # Sử dụng tối ưu hóa toán tử gộp của DuckDB (SQL Aggregation) trực tiếp thay vì kéo về Pandas tính toán
        query = """
            SELECT 
                COUNT(*) as total_days,
                MIN(date) as start_date,
                MAX(date) as end_date,
                AVG(sales) as mean_sales,
                STDDEV(sales) as std_sales,
                MAX(sales) as max_sales,
                AVG(CASE WHEN sales = 0 THEN 1.0 ELSE 0.0 END) as zero_ratio
            FROM sales 
            WHERE item_id = ? AND store_id = ?
        """
        res = conn.execute(query, [item_id, store_id]).fetchone()
        
        if not res or res[0] == 0:
            return {}

        total_days, start_dt, end_dt, mean_s, std_s, max_s, zero_rat = res
        
        # Định dạng ép kiểu chuẩn dữ liệu JSON trả ra bên ngoài API
        start_str = start_dt.strftime("%Y-%m-%d") if hasattr(start_dt, 'strftime') else str(start_dt)[:10]
        end_str = end_dt.strftime("%Y-%m-%d") if hasattr(end_dt, 'strftime') else str(end_dt)[:10]
        zero_rat = float(zero_rat) if zero_rat is not None else 0.0

        return {
            "item_id": item_id,
            "store_id": store_id,
            "total_days": total_days,
            "date_range": {
                "start": start_str,
                "end": end_str,
            },
            "mean_sales": round(float(mean_s), 4) if mean_s is not None else 0.0,
            "std_sales": round(float(std_s), 4) if std_s is not None else 0.0,
            "max_sales": round(float(max_s), 4) if max_s is not None else 0.0,
            "zero_ratio": round(zero_rat, 4),
            "demand_type": "intermittent" if zero_rat >= 0.3 else "regular",
        }

    def search_series(
        self,
        item_id_prefix: str = "",
        store_id: str = "",
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """
        Tìm kiếm nhanh danh mục chuỗi thời gian theo tiền tố hỗ trợ Autocomplete UI.
        Tối ưu tốc độ quét chuỗi ký tự bằng cấu trúc cú pháp DuckDB SQL.
        """
        conn = self._load()
        
        query = "SELECT DISTINCT item_id, store_id FROM sales WHERE 1=1"
        params = []
        
        if item_id_prefix:
            query += " AND UPPER(item_id) LIKE ?"
            params.append(f"{item_id_prefix.upper()}%")
        if store_id:
            query += " AND store_id = ?"
            params.append(store_id)
            
        query += " LIMIT ?"
        params.append(limit)
        
        pairs_df = conn.execute(query, params).df()
        return pairs_df.to_dict("records")

    def get_date_range(self) -> Dict[str, str]:
        """
        Lấy khoảng ranh giới thời gian (Start / End) của toàn bộ hệ thống dữ liệu lớn.
        """
        conn = self._load()
        query = "SELECT MIN(date), MAX(date) FROM sales"
        res = conn.execute(query).fetchone()
        
        if not res:
            return {"start": "", "end": ""}
            
        start_dt, end_dt = res
        start_str = start_dt.strftime("%Y-%m-%d") if hasattr(start_dt, 'strftime') else str(start_dt)[:10]
        end_str = end_dt.strftime("%Y-%m-%d") if hasattr(end_dt, 'strftime') else str(end_dt)[:10]
        
        return {
            "start": start_str,
            "end": end_str,
        }


# Singleton instance toàn cục
_data_service: Optional[DataService] = None


def get_data_service() -> DataService:
    global _data_service
    if _data_service is None:
        _data_service = DataService()
    return _data_service