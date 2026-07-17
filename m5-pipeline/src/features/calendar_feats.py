# calendar_feats.py
"""
Thêm calendar features vào sales_clean.parquet.

Nhóm cơ bản (đã có từ trước):
- day_of_week : int8, 0=Monday
- is_holiday  : int8, 0/1
- is_weekend  : int8, 0/1
- snap        : int8, 0/1

Nhóm mở rộng (Mức 2 + Mức 3 trong đề xuất cải tiến feature engineering):
- week_of_year, quarter, day_of_month, is_month_start, is_month_end
- snap_yesterday      : snap của ngày hôm trước (shift 1, không leak)
- snap_last7          : số ngày SNAP trong 7 ngày trước đó (shift 1, không leak)
- days_until_next_snap: số ngày tới lần SNAP tiếp theo (kể cả hôm nay)
                        Đây KHÔNG phải data leakage vì lịch SNAP được công bố
                        trước cho toàn bộ năm — nó là exogenous calendar info,
                        khác với leak từ target `sales`.

Sau khi tính xong: drop các cột trung gian date, event_name_1, state_id,
snap_CA/TX/WI, wm_yr_wk, weekday (giữ nguyên hành vi cũ).
"""
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

# Ngưỡng "không tìm thấy SNAP tương lai" (không nên xảy ra trong dữ liệu M5
# thật vì SNAP lặp lại hàng tháng, nhưng cần giá trị mặc định an toàn).
NO_FUTURE_SNAP_SENTINEL = 9999


def _days_until_next_flag(flag_values: np.ndarray) -> np.ndarray:
    """
    Với mảng 0/1 theo thứ tự thời gian tăng dần, trả về với mỗi vị trí i:
    số ngày tới lần flag=1 tiếp theo (0 nếu chính hôm nay đã là flag=1).

    Thuần vectorized bằng "reverse running-min", không cần vòng lặp Python.
    """
    n = len(flag_values)
    if n == 0:
        return np.array([], dtype="int32")

    idx_or_sentinel = np.where(flag_values == 1, np.arange(n), n)
    # running min từ phải sang trái -> vị trí gần nhất có flag=1 ở tương lai (hoặc hiện tại)
    next_idx = np.minimum.accumulate(idx_or_sentinel[::-1])[::-1]
    days_until = next_idx - np.arange(n)
    days_until = np.where(next_idx >= n, NO_FUTURE_SNAP_SENTINEL, days_until)
    return days_until.astype("int32")


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính toàn bộ calendar + SNAP-history features.

    Parameters
    ----------
    df : DataFrame từ sales_clean.parquet (13 cột, có date/event_name_1/
         state_id/snap_CA/snap_TX/snap_WI/wm_yr_wk/weekday)

    Returns
    -------
    df : DataFrame với các cột calendar mới, drop cột trung gian.
    """

    df = df.sort_values(["item_id", "store_id", "date"]).reset_index(drop=True)

    # ---- Nhóm cơ bản (giữ nguyên logic cũ) ----
    df["day_of_week"] = df["date"].dt.weekday.astype("int8")
    df["is_holiday"] = np.where(df["event_name_1"].notna(), 1, 0)
    df["is_weekend"] = np.where(df["day_of_week"].isin([5, 6]), 1, 0)
    df["snap"] = np.where(
        (df["state_id"] == "CA") & (df["snap_CA"] == 1) |
        (df["state_id"] == "TX") & (df["snap_TX"] == 1) |
        (df["state_id"] == "WI") & (df["snap_WI"] == 1),
        1, 0
    )

    # ---- Nhóm mở rộng: lịch (không phụ thuộc sales, an toàn 100%) ----
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype("int8")
    df["quarter"] = df["date"].dt.quarter.astype("int8")
    df["day_of_month"] = df["date"].dt.day.astype("int8")
    df["is_month_start"] = df["date"].dt.is_month_start.astype("int8")
    df["is_month_end"] = df["date"].dt.is_month_end.astype("int8")

    # ---- SNAP history: shift(1) để tránh leak (giống lag/rolling của sales) ----
    df["snap_yesterday"] = (
        df.groupby(["item_id", "store_id"])["snap"]
        .transform(lambda s: s.shift(1))
        .fillna(0)
        .astype("int8")
    )
    df["snap_last7"] = (
        df.groupby(["item_id", "store_id"])["snap"]
        .transform(lambda s: s.shift(1).rolling(window=7).sum())
        .fillna(0)
        .astype("int8")
    )

    # days_until_next_snap: exogenous, được phép nhìn lịch tương lai (không phải sales)
    df["days_until_next_snap"] = (
        df.groupby(["item_id", "store_id"])["snap"]
        .transform(lambda s: _days_until_next_flag(s.to_numpy()))
        .astype("int32")
    )

    df.drop(
        columns=["weekday", "wm_yr_wk", "event_name_1",
                 "state_id", "snap_CA", "snap_TX", "snap_WI"],
        inplace=True,
    )

    return df


def run_calendar():
    """
    1. Đọc sales_clean.parquet
    2. Gọi add_calendar_features()
    3. Assert đúng cột
    4. Ghi đè sales_clean.parquet
    """

    df_schema = pd.read_parquet(DATA_PROCESSED / "sales_clean.parquet", engine="pyarrow")

    df_with_calendar = add_calendar_features(df_schema)

    expected_columns = [
        "day_of_week", "is_holiday", "is_weekend", "snap",
        "week_of_year", "quarter", "day_of_month",
        "is_month_start", "is_month_end",
        "snap_yesterday", "snap_last7", "days_until_next_snap",
    ]
    assert all(col in df_with_calendar.columns for col in expected_columns), "Cột calendar không đúng"

    df_with_calendar["day_of_week"] = df_with_calendar["day_of_week"].astype("int8")
    df_with_calendar["is_holiday"] = df_with_calendar["is_holiday"].astype("int8")
    df_with_calendar["is_weekend"] = df_with_calendar["is_weekend"].astype("int8")
    df_with_calendar["snap"] = df_with_calendar["snap"].astype("int8")
    df_with_calendar["month"] = df_with_calendar["date"].dt.month.astype("int8")

    df_with_calendar.to_parquet(DATA_PROCESSED / "sales_clean.parquet", engine="pyarrow", index=False)

    print(df_with_calendar.info())

    pass


if __name__ == "__main__":
    run_calendar()