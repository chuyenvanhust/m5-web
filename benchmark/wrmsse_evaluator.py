"""
wrmsse_evaluator.py — WRMSSE chính xác cho tập mẫu 100 series.

Cải biến từ WRMSSEEvaluator (notebook Kaggle) để:
  1. Chỉ cần đúng 100 series mẫu (không cần toàn bộ 30.490).
  2. Tính đúng scale (mẫu số RMSSE): dùng lịch sử train của từng series,
     bỏ qua các leading zeros (đúng chuẩn Kaggle).
  3. Tính đúng weight: revenue = sales × sell_price trong 28 ngày cuối train,
     chuẩn hoá Σweight_i = 1 TRONG TẬP MẪU.
  4. WRMSSE = Σ (weight_i × RMSSE_i) — đúng công thức Kaggle Level-12.

Giải thích sự khác biệt với WRMSSE cuộc thi toàn phần:
  - Cuộc thi: roll-up 30.490 series lên 42.840 series (12 cấp),
    trọng số revenue so với TOÀN BỘ công ty.
  - Ở đây: chỉ Level-12 (item × store), trọng số chuẩn hoá trong 100 series.
  - Con số tuyệt đối sẽ khác leaderboard, nhưng ranking tương đối
    (model nào tốt hơn) là hoàn toàn chính xác.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
_RAW  = _ROOT / "m5-pipeline" / "data" / "raw"


# ── Đọc dữ liệu gốc (cached at module level) ─────────────────────────────────

_CALENDAR:   Optional[pd.DataFrame] = None
_PRICES:     Optional[pd.DataFrame] = None
_TRAIN_WIDE: Optional[pd.DataFrame] = None   # wide-format 1947 cols


def _get_calendar() -> pd.DataFrame:
    global _CALENDAR
    if _CALENDAR is None:
        _CALENDAR = pd.read_csv(_RAW / "calendar.csv")
    return _CALENDAR


def _get_prices() -> pd.DataFrame:
    global _PRICES
    if _PRICES is None:
        _PRICES = pd.read_csv(_RAW / "sell_prices.csv")
    return _PRICES


def _get_train_wide() -> pd.DataFrame:
    """Đọc toàn bộ sales_train_evaluation.csv (1 lần, cache lại)."""
    global _TRAIN_WIDE
    if _TRAIN_WIDE is None:
        path = _RAW / "sales_train_evaluation.csv"
        _TRAIN_WIDE = pd.read_csv(path)
    return _TRAIN_WIDE


# ── Core class ────────────────────────────────────────────────────────────────

class SampledWRMSSE:
    """
    Tính WRMSSE Level-12 chính xác theo chuẩn Kaggle cho một tập mẫu.

    Parameters
    ----------
    sampled_ids : list of (item_id, store_id)
        Danh sách các series được đánh giá.
    train_end_d : int
        Ngày cuối của tập train tính bằng d-number:
        1913 = Validation split (d_1914..d_1941 là test).
        1941 = Evaluation split (d_1942..d_1969 là test).
    horizon : int
        Số ngày dự báo (28).
    """

    WEIGHT_WINDOW = 28  # 28 ngày cuối train để tính weight revenue

    def __init__(
        self,
        sampled_ids: list[tuple[str, str]],
        train_end_d: int = 1913,
        horizon: int = 28,
    ):
        self.sampled_ids  = list(sampled_ids)
        self.train_end_d  = train_end_d
        self.horizon      = horizon

        print(f"[WRMSSE] Đang tính scale và weights cho {len(sampled_ids)} series (train_end_d={train_end_d})...")
        self._scale:   np.ndarray = self._build_scale()    # shape (N,)
        self._weights: np.ndarray = self._build_weights()  # shape (N,), sum=1
        print(f"[WRMSSE] Sẵn sàng. Weight range: [{self._weights.min():.4f}, {self._weights.max():.4f}]")

    # ── internal builders ────────────────────────────────────────────────────

    def _get_filtered_train(self) -> pd.DataFrame:
        """Lọc sales_train_evaluation.csv chỉ lấy các series mẫu, trả về wide format."""
        train = _get_train_wide()
        train = train.copy()
        train["_key"] = train["item_id"] + "__" + train["store_id"]
        key_set = {f"{item}__{store}" for item, store in self.sampled_ids}
        return train[train["_key"].isin(key_set)].set_index("_key")

    def _build_scale(self) -> np.ndarray:
        """
        scale_i = mean((y[t] - y[t-1])^2) trên lịch sử train, bỏ leading zeros.
        Đây là mẫu số (denominator) của RMSSE — đúng chuẩn Kaggle.
        """
        sub = self._get_filtered_train()
        d_cols = [c for c in sub.columns if c.startswith("d_")
                  and int(c[2:]) <= self.train_end_d]

        scales = []
        for item_id, store_id in self.sampled_ids:
            key = f"{item_id}__{store_id}"
            if key not in sub.index:
                scales.append(1.0)
                continue
            vals = sub.loc[key, d_cols].values.astype(float)
            # Bỏ leading zeros (đúng chuẩn Kaggle WRMSSEEvaluator.get_scale)
            first_nz = np.argmax(vals != 0)
            vals = vals[first_nz:]
            if len(vals) >= 2:
                scale = np.mean((vals[1:] - vals[:-1]) ** 2)
            else:
                scale = 1.0
            scales.append(max(float(scale), 1e-8))  # tránh chia 0

        return np.array(scales, dtype=float)

    def _build_weights(self) -> np.ndarray:
        """
        weight_i = Σ_{t in window}(sales[t] × sell_price[t])
        trong 28 ngày cuối tập train.
        Chuẩn hoá Σ weight_i = 1 trong tập mẫu.
        """
        sub = self._get_filtered_train()
        calendar = _get_calendar()
        prices = _get_prices()

        # Mapping d → wm_yr_wk
        d_to_wk: dict[str, int] = calendar.set_index("d")["wm_yr_wk"].to_dict()

        # Các cột d trong cửa sổ weight
        w_start = self.train_end_d - self.WEIGHT_WINDOW + 1
        w_cols  = [f"d_{d}" for d in range(w_start, self.train_end_d + 1)
                   if f"d_{d}" in sub.columns]

        # Index prices để lookup nhanh
        price_idx = prices.set_index(["store_id", "item_id", "wm_yr_wk"])["sell_price"]

        weights = []
        for item_id, store_id in self.sampled_ids:
            key = f"{item_id}__{store_id}"
            if key not in sub.index:
                weights.append(0.0)
                continue

            row = sub.loc[key]
            revenue = 0.0
            for col in w_cols:
                d_str = f"d_{col[2:]}" if not col.startswith("d_d_") else col
                # d_to_wk uses "d_NNN" string format
                wk = d_to_wk.get(col, None)
                if wk is None:
                    continue
                try:
                    price = float(price_idx.loc[(store_id, item_id, wk)])
                except (KeyError, TypeError):
                    price = 0.0
                qty = float(row.get(col, 0))
                revenue += qty * price
            weights.append(max(revenue, 0.0))

        w_arr = np.array(weights, dtype=float)
        total = w_arr.sum()
        if total > 0:
            w_arr /= total
        else:
            w_arr = np.ones(len(w_arr), dtype=float) / len(w_arr)

        return w_arr

    # ── Public API ────────────────────────────────────────────────────────────

    def compute_wrmsse(
        self,
        forecasts: dict[tuple[str, str], np.ndarray],
        actuals:   dict[tuple[str, str], np.ndarray],
    ) -> dict:
        """
        Tính WRMSSE và RMSSE từng series.

        Parameters
        ----------
        forecasts : {(item_id, store_id): array shape (H,)}
        actuals   : {(item_id, store_id): array shape (H,)}

        Returns
        -------
        dict:
            wrmsse            : float  — điểm WRMSSE tổng hợp
            rmsse_per_series  : {(item_id, store_id): float}
            weight_per_series : {(item_id, store_id): float}
            n_valid           : int
        """
        rmsse_arr  = np.zeros(len(self.sampled_ids), dtype=float)
        valid_mask = np.zeros(len(self.sampled_ids), dtype=bool)

        for i, (item_id, store_id) in enumerate(self.sampled_ids):
            key = (item_id, store_id)
            if key not in forecasts or key not in actuals:
                continue
            y_hat = np.asarray(forecasts[key], dtype=float)
            y     = np.asarray(actuals[key],   dtype=float)
            n = min(len(y_hat), len(y))
            if n == 0:
                continue
            mse     = np.mean((y[:n] - y_hat[:n]) ** 2)
            scale_i = self._scale[i]
            rmsse_i = float(np.sqrt(mse / scale_i))
            rmsse_arr[i]  = rmsse_i
            valid_mask[i] = True

        # Re-normalise weights chỉ trên valid entries
        valid_w = self._weights.copy()
        valid_w[~valid_mask] = 0.0
        total_w = valid_w.sum()
        if total_w > 0:
            valid_w /= total_w

        wrmsse = float(np.dot(valid_w, rmsse_arr))

        rmsse_per  = {
            self.sampled_ids[i]: round(float(rmsse_arr[i]), 4)
            for i in range(len(self.sampled_ids)) if valid_mask[i]
        }
        weight_per = {
            self.sampled_ids[i]: round(float(self._weights[i]), 6)
            for i in range(len(self.sampled_ids))
        }

        return {
            "wrmsse":             round(wrmsse, 4),
            "rmsse_per_series":   rmsse_per,
            "weight_per_series":  weight_per,
            "n_valid":            int(valid_mask.sum()),
        }


# ── Singleton factory (lazy init theo train_end_d) ────────────────────────────

_evaluator_cache: dict[tuple, SampledWRMSSE] = {}


def get_sampled_wrmsse(
    sampled_ids: list[tuple[str, str]],
    train_end_d: int = 1913,
    horizon: int = 28,
) -> SampledWRMSSE:
    """
    Trả về (hoặc tạo mới) SampledWRMSSE cho tập sampled_ids.
    Cache theo (frozenset(ids), train_end_d).
    """
    cache_key = (frozenset(sampled_ids), train_end_d, horizon)
    if cache_key not in _evaluator_cache:
        _evaluator_cache[cache_key] = SampledWRMSSE(sampled_ids, train_end_d, horizon)
    return _evaluator_cache[cache_key]
