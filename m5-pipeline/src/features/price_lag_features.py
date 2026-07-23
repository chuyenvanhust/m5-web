# price_lag_features.py
"""
Feature engineering nâng cao dựa trên sales/sell_price, thêm vào
sales_clean.parquet sau bước calendar_feats.

Toàn bộ feature ở đây PHẢI được tính trên lịch sử tính đến t-1
(shift(1) trước khi rolling/lag) để không leak target `sales` của ngày t.
Ngoại lệ duy nhất là các feature price (`sell_price`, `price_change`, ...)
vì sell_price là biến ngoại sinh, được biết trước tại thời điểm dự báo
(không phải target cần dự báo).

Nhóm feature (Mức 1 — rất nên có):
    lag_1, lag_2, lag_3, lag_5, lag_7, lag_14, lag_28
    rolling_mean_3, rolling_mean_7, rolling_mean_14, rolling_mean_28, rolling_mean_56
    rolling_std_7, rolling_std_28
    rolling_max_7, rolling_min_7

Nhóm feature (Mức 2 — price):
    price_change, price_change_7, price_ratio, days_since_price_change

Nhóm feature (Mức 3 — nâng cao):
    days_since_last_sale, consecutive_zero (độ dài chuỗi 0 liên tiếp,
    tính đến hết ngày t-1)

QUAN TRỌNG: hàm `_build_future_row()` trong backend (LightGBM model)
PHẢI tái tạo đúng logic của các hàm dưới đây khi forecast recursive,
nếu không model sẽ không nhận được các feature mới trong lúc dự báo.

=== LƯU Ý VỀ HIỆU NĂNG / BỘ NHỚ (đọc trước khi sửa) ===
Bản đầu tiên của file này dùng `groupby(...).apply(func)` — func trả về
cả một DataFrame cho MỖI series (30,490 series trên 59M dòng thật của
M5). Với dữ liệu thật, cách này khiến pandas phải dựng lại ~30k
DataFrame nhỏ rồi ghép/consolidate lại, gây `numpy.core._exceptions.
ArrayMemoryError` (đòi cấp phát nhiều GiB) trên máy RAM thường (16-32GB).

Bản này viết lại HOÀN TOÀN bằng các phép groupby vector hóa gốc của
pandas (`shift`, `rolling` qua `transform`, `cumcount`, `cummax`) —
KHÔNG dùng `.apply()` trả về DataFrame ở bất kỳ đâu. Đây là kỹ thuật
tương tự file `lag.py` gốc (rolling_7/rolling_28/lag_7/14/28) vốn đã
chạy ổn định trên 59M dòng.
"""
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

LAG_WINDOWS = [1, 2, 3, 5, 7, 14, 28]
ROLLING_MEAN_WINDOWS = [3, 7, 14, 28, 56]
ROLLING_STD_WINDOWS = [7, 28]
ROLLING_MINMAX_WINDOWS = [7]

GROUP_KEYS = ["item_id", "store_id"]

FINAL_COLUMNS = [
    "date", "item_id", "store_id", "sales",
    "day_of_week", "month", "is_holiday", "is_weekend", "snap",
    "week_of_year", "quarter", "day_of_month", "is_month_start", "is_month_end",
    "snap_yesterday", "snap_last7", "days_until_next_snap",
    "sell_price", "price_change", "price_change_7", "price_ratio", "days_since_price_change",
    "lag_1", "lag_2", "lag_3", "lag_5", "lag_7", "lag_14", "lag_28",
    "rolling_mean_3", "rolling_mean_7", "rolling_mean_14", "rolling_mean_28", "rolling_mean_56",
    "rolling_std_7", "rolling_std_28",
    "rolling_max_7", "rolling_min_7",
    "days_since_last_sale", "consecutive_zero", "ratio_mean_56",
]


def _days_since_last_true(df: pd.DataFrame, flag: pd.Series, group_keys=GROUP_KEYS) -> pd.Series:
    """
    Vectorized "số ngày kể từ lần flag=True gần nhất" (0 nếu flag hôm nay
    True), reset độc lập theo từng nhóm (item_id, store_id).

    Kỹ thuật: dùng `cumcount` (vị trí trong nhóm) + `cummax` (vị trí gần
    nhất có flag=True trong nhóm) — cả hai đều là phép groupby vector hóa
    gốc của pandas, KHÔNG dùng .apply().
    """
    local_idx = df.groupby(group_keys, sort=False).cumcount()
    idx_if_true = pd.Series(
        np.where(flag.to_numpy(), local_idx.to_numpy(), -1), index=df.index
    )
    last_true_idx = idx_if_true.groupby([df[k] for k in group_keys], sort=False).cummax()

    days_since = local_idx - last_true_idx
    days_since = np.where(last_true_idx < 0, local_idx + 1, days_since)
    return pd.Series(days_since, index=df.index).astype("int32")


def add_price_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính toàn bộ lag/rolling/price/advanced feature cho toàn bộ dataframe.
    Toàn bộ phép tính đều dùng groupby().shift/rolling/cumcount/cummax
    (vector hóa, an toàn bộ nhớ trên 59M dòng) — không dùng apply().

    Parameters
    ----------
    df : DataFrame đã có calendar features

    Returns
    -------
    df : DataFrame với đầy đủ cột theo FINAL_COLUMNS
    """
    df = df.sort_values(GROUP_KEYS + ["date"]).reset_index(drop=True)
    grp_sales = df.groupby(GROUP_KEYS, sort=False)["sales"]

    # Lịch sử tính đến hết ngày t-1 — dùng cho mọi rolling/advanced feature
    # sales-based để tránh leak target của ngày t.
    sales_hist = grp_sales.shift(1)

    # ---- Lag ----
    for w in LAG_WINDOWS:
        df[f"lag_{w}"] = grp_sales.shift(w)

    # ---- Rolling mean/std/max/min trên sales_hist ----
    # Gắn sales_hist vào df tạm để groupby-transform theo đúng group keys.
    df["_sales_hist"] = sales_hist
    grp_hist = df.groupby(GROUP_KEYS, sort=False)["_sales_hist"]

    for w in ROLLING_MEAN_WINDOWS:
        df[f"rolling_mean_{w}"] = grp_hist.transform(lambda s, w=w: s.rolling(window=w).mean())
    for w in ROLLING_STD_WINDOWS:
        df[f"rolling_std_{w}"] = grp_hist.transform(lambda s, w=w: s.rolling(window=w).std())
    for w in ROLLING_MINMAX_WINDOWS:
        df[f"rolling_max_{w}"] = grp_hist.transform(lambda s, w=w: s.rolling(window=w).max())
        df[f"rolling_min_{w}"] = grp_hist.transform(lambda s, w=w: s.rolling(window=w).min())

    rolling_median_56 = grp_hist.transform(lambda s: s.rolling(window=56).median())
    df["ratio_mean_56"] = np.where(
        rolling_median_56 > 0,
        df["rolling_mean_56"] / rolling_median_56,
        1.0
    )

    # ---- Price features (sell_price là exogenous, biết trước) ----
    grp_price = df.groupby(GROUP_KEYS, sort=False)["sell_price"]
    price_shift1 = grp_price.shift(1)
    price_shift7 = grp_price.shift(7)
    df["price_change"] = df["sell_price"] - price_shift1
    df["price_change_7"] = df["sell_price"] - price_shift7

    rolling_price_28 = grp_price.transform(lambda s: s.rolling(window=28).mean())
    df["price_ratio"] = np.where(
        rolling_price_28.notna() & (rolling_price_28 != 0),
        df["sell_price"] / rolling_price_28,
        1.0,
    )

    price_changed_flag = price_shift1.isna() | (df["sell_price"] != price_shift1)
    df["days_since_price_change"] = _days_since_last_true(df, price_changed_flag)

    # ---- Advanced: dựa trên lịch sử tới t-1 (KHÔNG leak sales của hôm nay) ----
    sales_hist_filled = df["_sales_hist"].fillna(0)
    positive_hist_flag = sales_hist_filled > 0

    df["days_since_last_sale"] = _days_since_last_true(df, positive_hist_flag)
    # consecutive_zero(t) == days_since_last_sale(t) theo đúng định nghĩa:
    # cả hai đều là "khoảng cách tới lần bán hàng gần nhất" — khi hôm đó
    # sales_hist == 0 thì đây chính là độ dài chuỗi 0 liên tiếp; khi
    # sales_hist > 0 thì khoảng cách = 0, đúng nghĩa "không có chuỗi 0".
    df["consecutive_zero"] = df["days_since_last_sale"]

    df.drop(columns=["_sales_hist"], inplace=True)

    return df


def _finalize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Ép dtype cuối cùng — dùng chung cho run_features() (in-memory) và
    run_features_batched() (streaming theo store) để đảm bảo output giống hệt nhau."""
    float_cols = [
        "sales", "sell_price", "price_change", "price_change_7", "price_ratio",
    ] + [f"lag_{w}" for w in LAG_WINDOWS] \
      + [f"rolling_mean_{w}" for w in ROLLING_MEAN_WINDOWS] \
      + [f"rolling_std_{w}" for w in ROLLING_STD_WINDOWS] \
      + [f"rolling_max_{w}" for w in ROLLING_MINMAX_WINDOWS] \
      + [f"rolling_min_{w}" for w in ROLLING_MINMAX_WINDOWS] \
      + ["ratio_mean_56"]

    for c in float_cols:
        df[c] = df[c].astype("float32")

    int_cols = ["days_until_next_snap", "days_since_price_change",
                "days_since_last_sale", "consecutive_zero"]
    for c in int_cols:
        df[c] = df[c].astype("int32")

    return df


def run_features():
    """
    1. Đọc sales_clean.parquet (đã qua calendar_feats)
    2. Gọi add_price_lag_features()
    3. Assert đúng cột / shape
    4. Ghi đè sales_clean.parquet

    LƯU Ý: hàm này nạp TOÀN BỘ dataset vào RAM cùng lúc. Trên dataset
    thật M5 (~59M dòng), điều này có thể cần hàng chục GB RAM tùy máy.
    Nếu máy RAM hạn chế (< 16GB) hoặc gặp MemoryError, dùng
    `run_features_batched()` thay thế — xử lý từng store một, giữ RAM
    đỉnh chỉ bằng khoảng 1/10 (vì M5 có 10 store).
    """

    df = pd.read_parquet(DATA_PROCESSED / "sales_clean.parquet", engine="pyarrow")

    df_full = add_price_lag_features(df)

    df_full = df_full[FINAL_COLUMNS]

    assert list(df_full.columns) == FINAL_COLUMNS, \
        f"Schema sai: {list(df_full.columns)}"
    assert df_full.shape[1] == len(FINAL_COLUMNS), \
        f"Expected {len(FINAL_COLUMNS)} cols, got {df_full.shape[1]}"

    df_full = _finalize_dtypes(df_full)

    df_full.to_parquet(
        DATA_PROCESSED / "sales_clean.parquet",
        engine="pyarrow",
        index=False,
    )
    print(f"Saved: {df_full.shape}")
    print(df_full.info())


def run_features_batched():
    """
    Bản thay thế memory-safe của `run_calendar() + run_features()`:
    xử lý TỪNG STORE một (đọc → calendar_feats → price_lag_features →
    ghi streaming bằng pyarrow.ParquetWriter), thay vì nạp toàn bộ 59M
    dòng vào RAM cùng lúc.

    Dùng hàm này thay cho `run_calendar()` + `run_features()` nếu máy
    gặp MemoryError / ArrayMemoryError khi chạy trên dataset thật.
    Kết quả cuối cùng (schema, giá trị) giống hệt cách chạy tuần tự
    calendar_feats → price_lag_features trên toàn bộ dataframe, vì mỗi
    store là một tập series độc lập (lag/rolling/price feature không
    bao giờ cần nhìn sang store khác).
    """
    import gc
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.features.calendar_feats import add_calendar_features

    src_path = DATA_PROCESSED / "sales_clean.parquet"
    tmp_path = DATA_PROCESSED / "sales_clean.tmp.parquet"

    stores = pd.read_parquet(src_path, columns=["store_id"])["store_id"].unique()
    print(f"--- Chạy features theo batch cho {len(stores)} store ---")

    writer = None
    try:
        for store in stores:
            print(f"  >>> store {store}")
            chunk = pd.read_parquet(
                src_path, engine="pyarrow", filters=[("store_id", "=", store)]
            )

            chunk = add_calendar_features(chunk)
            chunk = add_price_lag_features(chunk)
            chunk = chunk[FINAL_COLUMNS]

            assert list(chunk.columns) == FINAL_COLUMNS, \
                f"Schema sai ở store {store}: {list(chunk.columns)}"

            chunk = _finalize_dtypes(chunk)

            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, table.schema)
            writer.write_table(table)

            del chunk, table
            gc.collect()
    finally:
        if writer is not None:
            writer.close()

    tmp_path.replace(src_path)
    print("Hoàn thành batch features (đã ghi đè sales_clean.parquet).")


# Giữ tên cũ để tương thích ngược với các script/notebook có thể import run_lag
run_lag = run_features

if __name__ == "__main__":
    run_features_batched()