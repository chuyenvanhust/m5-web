"""
LightGBM Forecaster.

=== Lịch sử thay đổi & lý do (đọc trước khi sửa tiếp) ===

v1 (baseline): 11 feature cơ bản (lag_7/14/28, rolling_7/28, calendar).

v2 ("cải tiến" trước đây, ĐÃ GỠ BỎ): dùng exponential-weighted rolling
riêng trong `_build_future_row()` + threshold ép về 0 khi pred < 1.0 +
tweedie_variance_power tăng dần. Vấn đề: exponential rolling lúc PREDICT
không khớp với rolling MEAN thường (không trọng số) dùng lúc TRAIN.

v3: pipeline mở rộng lên 36 feature + `_build_future_row()` viết lại để
tái tạo CHÍNH XÁC từng feature y hệt logic pipeline.

v4: bỏ `min(min_child_samples, 3)` (UI bypass), thêm tweedie_variance_power
tunable, lưu raw float (không round) vào history đệ quy để lag/rolling bước
sau không bị nhiễu 0/1, num_leaves 31→63 / min_child_samples 20→5.

v5 — chuyển từ RECURSIVE sang DIRECT-LIKE (bucket theo horizon):
  - VẤN ĐỀ của v4: recursive forecast (dự báo t+1 dùng làm input cho t+2)
    khiến sai số cộng dồn qua từng bước — dù đã lưu raw float (không
    round) để giảm nhiễu, sai số của model vẫn lan truyền vào lag/rolling
    của các bước sau.
  - GIẢI PHÁP: chia horizon thành 2-3 "bucket" (1-7 / 8-14 / 15+), mỗi
    bucket có 1 model riêng, dự báo THEO KIỂU DIRECT — nghĩa là:
      + Các feature lag/rolling/days_since_last_sale/consecutive_zero
        được tính 1 LẦN DUY NHẤT tại "gốc" (train_end), dùng TOÀN BỘ dữ
        liệu THẬT (không có giá trị dự báo nào được nạp lại) — do đó
        KHÔNG CÒN sai số cộng dồn ở nhóm feature này.
      + Các feature lịch/giá/SNAP (is_holiday, snap, sell_price, ...)
        vẫn được tính riêng cho từng ngày dự báo vì chúng exogenous
        (biết trước, không phụ thuộc sales) — không đổi so với trước.
      + Thêm feature `horizon_step` (khoảng cách ngày so với gốc) để 1
        model/bucket học được cách sai số/decay thay đổi theo khoảng
        cách dự báo, thay vì coi mọi bước là như nhau.
    Cách train: với mỗi h trong bucket [lo, hi], tạo 1 tập ví dụ training
    (feature tại thời điểm t, target = sales(t + h - 1)) bằng
    `train["sales"].shift(-(h-1))`, rồi gộp (concat) các h trong cùng
    bucket lại để train 1 model duy nhất cho bucket đó.
  - BỎ ZERO_THRESHOLD: ngưỡng cũ (`raw<0.5 → 0`) thực chất KHÔNG làm thay
    đổi output cuối cùng, vì `output = round(raw)` vốn đã làm tròn mọi
    raw<0.5 về 0. Ngưỡng cũ chỉ có tác dụng khi raw được NẠP LẠI vào
    history cho bước đệ quy tiếp theo — cơ chế này không còn tồn tại ở
    thiết kế direct-like, nên ngưỡng trở thành thừa và được bỏ.
  - Tweedie variance power: default 1.2 → 1.0 (Poisson). Theo EDA của
    dataset (zero_sales_ratio ~68%), Poisson-like thường nhạy hơn với các
    sự kiện bán hàng đơn lẻ. Optuna tuning (benchmark/tune_params.py) vẫn
    tự do tìm giá trị khác trong [1.0, 1.9] nếu phù hợp hơn cho series cụ
    thể.
  - Feature mới:
      + `lag1_max7_ratio` = lag_1 / rolling_max_7 — so sánh giá trị GẦN
        NHẤT ĐÃ BIẾT với đỉnh 7 ngày gần đây, giúp model nhận diện "đang
        trong pha tăng/giảm so với đỉnh". LƯU Ý: đề xuất ban đầu là
        "sales hôm nay / rolling_max_7" — đây là LEAKAGE vì dùng chính
        giá trị cần dự báo làm feature đầu vào. Đã sửa dùng lag_1 (giá
        trị đã biết) thay vì sales hiện tại.
      + `is_day_before_snap` = snap của NGÀY MAI. Không leak vì lịch SNAP
        được công bố trước (exogenous), tương tự cách `snap_yesterday`
        đã làm.
  - `min_child_samples` tự thích ứng theo đặc tính CHÍNH series đang
    train (`auto_min_child_samples`, mặc định bật): series thưa/bán chậm
    tự nâng min_child_samples để chống overfit nhiễu; series bán đều giữ
    nguyên giá trị người dùng/Optuna chọn. Tắt toggle để luôn dùng đúng
    giá trị slider.

v6 (hiện tại) — GLOBAL ARCHITECTURE:
  - VẤN ĐỀ của v5: mỗi request train riêng 1 series (~1,900 dòng) →
    chậm (30-45s) VÀ model quá yếu vì dữ liệu ít. Tuning cũng sai
    lệch vì tìm hyperparameter trên dữ liệu nhỏ.
  - GIẢI PHÁP: chuyển sang kiến trúc Store-Level Global:
      + TRAINING OFFLINE: train 10 model riêng (1/store), mỗi model học
        từ TOÀN BỘ ~3,000 items trong store (~6 triệu dòng) → model cực
        mạnh vì học được cross-series correlation.
      + CATEGORICAL FEATURES: thêm item_id, dept_id, cat_id làm
        categorical features → model phân biệt được hành vi từng
        item/category TRONG cùng 1 model.
      + SERVING: API chỉ load model pretrained (vài MB) → predict
        tức thì (< 1 giây thay vì 30 giây).
      + BỎ round(): trả về raw float để giảm sai số RMSSE.
  - TUNING: Optuna "Global Mini" — gộp 100 series thành 1 DataFrame
    duy nhất (~190K dòng), fit 1 lần → tìm hyperparameter phù hợp cho
    dữ liệu gộp, không bị sai lệch như tune trên 1 series riêng lẻ.
  - TWEEDIE/POISSON: Optuna tự chọn objective (poisson hoặc tweedie
    với variance_power tối ưu) thay vì cố định.
  - BACKWARD COMPAT: chế độ Local (train từng series khi request) vẫn
    hoạt động cho ARIMA/LSTM và khi chưa có pretrained model.

QUAN TRỌNG: nếu m5-pipeline đổi feature (thêm/bớt/đổi tên) trong
FEATURE_COLS, phải cập nhật đồng bộ ở đây. Riêng 2 feature engineered
(`lag1_max7_ratio`, `is_day_before_snap`) và `horizon_step` được tính
TRỰC TIẾP trong file này (không phụ thuộc pipeline) để tránh rủi ro lệch
schema giữa train/serving.
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Any
from .base import BaseForecaster

try:
    import lightgbm as lgb
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False


# Phải khớp 1-1 với FINAL_COLUMNS (trừ date/item_id/store_id/sales) trong
# m5-pipeline/src/features/price_lag_features.py
FEATURE_COLS = [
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

# Feature engineered THÊM trong model này (KHÔNG cần pipeline sinh ra) —
# xem changelog v5. is_day_before_snap là exogenous (theo ngày dự báo),
# lag1_max7_ratio là "origin feature" (đóng băng tại train_end).
ENGINEERED_FEATURE_COLS = ["lag1_max7_ratio", "is_day_before_snap"]

# Feature horizon_step — khoảng cách (số ngày) so với train_end, giúp 1
# model/bucket học quan hệ theo khoảng cách dự báo (direct-like, xem v5).
HORIZON_STEP_COL = "horizon_step"

# ── v6 Global: categorical features cho Store-Level model ──────────────
# Khi train Global (1 model cho cả store ~3,000 items), model cần phân biệt
# item nào đang dự báo → thêm item_id/dept_id/cat_id làm categorical feature.
# dept_id và cat_id được EXTRACT từ item_id (vd FOODS_3_246 → cat=FOODS,
# dept=FOODS_3) — không cần cột riêng trong parquet.
GLOBAL_CATEGORICAL_COLS = ["item_id", "dept_id", "cat_id"]

MODEL_FEATURE_COLS = FEATURE_COLS + ENGINEERED_FEATURE_COLS + [HORIZON_STEP_COL]

# Feature cols khi train Global — thêm categorical identifiers
GLOBAL_MODEL_FEATURE_COLS = GLOBAL_CATEGORICAL_COLS + MODEL_FEATURE_COLS

# Thư mục lưu model pretrained (tạo bởi benchmark/train_store_models.py)
_BASE = Path(__file__).resolve().parent.parent.parent
PRETRAINED_DIR = _BASE / "models" / "pretrained"

LAG_WINDOWS          = [1, 2, 3, 5, 7, 14, 28]
ROLLING_MEAN_WINDOWS = [3, 7, 14, 28, 56]
ROLLING_STD_WINDOWS  = [7, 28]
ROLLING_MINMAX_WINDOWS = [7]

NO_FUTURE_SNAP_SENTINEL = 9999

# Cap tỷ lệ lag1_max7_ratio để tránh giá trị cực đoan khi rolling_max_7 rất
# nhỏ (gần 0) làm ratio nổ lớn — không ảnh hưởng dữ liệu gốc, chỉ feature.
_RATIO_CAP = 5.0
_RATIO_EPS = 1e-6

# Mô tả chức năng từng feature — dùng để hiển thị cùng feature importance
# (xem get_feature_importance()), giúp người đọc hiểu "quan trọng" nghĩa là
# gì mà không cần đọc code. Nhóm theo chức năng để dễ tra cứu.
FEATURE_DESCRIPTIONS: dict[str, str] = {
    # Calendar cơ bản
    "day_of_week":    "Thứ trong tuần (0=Thứ Hai) — nắm bắt weekend lift (~30-37% theo EDA)",
    "month":          "Tháng (1-12) — mùa vụ nhẹ, chủ yếu ảnh hưởng nhóm FOODS",
    "is_holiday":     "Có phải ngày lễ/sự kiện — tác động khác nhau tuỳ loại (LaborDay tăng, Christmas giảm)",
    "is_weekend":     "Thứ 7/Chủ nhật — nhu cầu mua sắm tăng rõ rệt so với ngày thường",
    "week_of_year":   "Tuần trong năm (1-53) — bắt chu kỳ dài hơn month",
    "quarter":        "Quý (1-4) — mùa vụ thô, ít chi tiết hơn month",
    "day_of_month":   "Ngày trong tháng — có thể liên quan chu kỳ lương/chi tiêu",
    "is_month_start": "Ngày đầu tháng — hành vi mua sắm có thể khác biệt",
    "is_month_end":   "Ngày cuối tháng — hành vi mua sắm có thể khác biệt",
    # SNAP
    "snap":                 "Ngày SNAP hôm nay — tăng doanh số +8% (CA) đến +22% (WI) theo EDA",
    "snap_yesterday":       "SNAP hôm qua — hiệu ứng dư âm sau ngày trợ cấp",
    "snap_last7":           "Số ngày SNAP trong 7 ngày gần nhất — mức độ 'bão hoà' trợ cấp gần đây",
    "days_until_next_snap": "Số ngày tới đợt SNAP kế tiếp — hành vi tích trữ/chờ đợi",
    "is_day_before_snap":   "[Mới v5] Ngày mai là SNAP — mua sắm chuẩn bị trước",
    # Giá
    "sell_price":             "Giá bán hiện tại",
    "price_change":           "Chênh lệch giá so với hôm qua — phát hiện tăng/giảm giá đột ngột",
    "price_change_7":         "Chênh lệch giá so với 7 ngày trước",
    "price_ratio":            "Tỷ lệ giá hiện tại / giá trung bình 28 ngày — phát hiện khuyến mãi",
    "days_since_price_change": "Số ngày kể từ lần đổi giá gần nhất — độ 'ổn định' giá",
    # Lag
    "lag_1":  "Sales cách 1 ngày — tín hiệu gần nhất, thường quan trọng nhất",
    "lag_2":  "Sales cách 2 ngày",
    "lag_3":  "Sales cách 3 ngày",
    "lag_5":  "Sales cách 5 ngày",
    "lag_7":  "Sales cùng thứ tuần trước — nắm bắt chu kỳ tuần",
    "lag_14": "Sales cùng thứ 2 tuần trước",
    "lag_28": "Sales cùng thứ 4 tuần trước — chu kỳ tháng",
    # Rolling
    "rolling_mean_3":  "Trung bình 3 ngày gần nhất — xu hướng rất ngắn hạn",
    "rolling_mean_7":  "Trung bình 7 ngày gần nhất — xu hướng tuần",
    "rolling_mean_14": "Trung bình 14 ngày gần nhất",
    "rolling_mean_28": "Trung bình 28 ngày gần nhất — xu hướng tháng",
    "rolling_mean_56": "Trung bình 56 ngày gần nhất — xu hướng dài hạn/mùa vụ",
    "rolling_std_7":   "Độ lệch chuẩn 7 ngày — mức độ biến động ngắn hạn",
    "rolling_std_28":  "Độ lệch chuẩn 28 ngày — mức độ biến động dài hạn",
    "rolling_max_7":   "Giá trị lớn nhất 7 ngày gần nhất — mốc 'đỉnh' gần đây",
    "rolling_min_7":   "Giá trị nhỏ nhất 7 ngày gần nhất — mốc 'đáy' gần đây",
    "days_since_last_sale": "Số ngày kể từ lần bán gần nhất — đặc trưng riêng cho intermittent demand",
    "consecutive_zero":     "Số ngày liên tiếp = 0 tính đến hiện tại — độ 'nguội' của series",
    "ratio_mean_56":        "Tỷ lệ giữa trung bình và trung vị 56 ngày — đặc trưng cho độ lệch của phân phối dự báo",
    # Engineered v5
    "lag1_max7_ratio":    "[Mới v5] lag_1 / rolling_max_7 — đang ở gần đỉnh hay đã hạ nhiệt so với tuần trước",
    "horizon_step":       "[Mới v5] Khoảng cách (ngày) so với gốc dự báo — giúp model học decay theo horizon",
}


def _make_horizon_buckets(horizon: int) -> list[tuple[int, int]]:
    """
    Chia horizon thành tối đa 3 bucket liên tiếp — mỗi bucket dùng 1 model
    direct-like riêng (xem changelog v5). Càng xa gốc, model càng cần học
    một "chế độ" khác (biến động tích lũy nhiều hơn), nên tách riêng thay
    vì dùng 1 model duy nhất cho toàn bộ horizon.
    """
    if horizon <= 7:
        return [(1, horizon)]
    if horizon <= 14:
        return [(1, 7), (8, horizon)]
    return [(1, 7), (8, 14), (15, horizon)]


class LgbmForecaster(BaseForecaster):

    MODEL_ID    = "lgbm"
    MODEL_NAME  = "LightGBM"
    DESCRIPTION = (
        "Gradient Boosting Tree — Global Store-Level (v6). "
        "Train offline 1 model/store (~3,000 items, ~6M dòng), dự báo tức thì < 1s. "
        "Direct-like (2-3 bucket theo horizon), 36+2 feature + item_id/dept_id/cat_id "
        "categorical, Tweedie/Poisson auto-select."
    )

    # True: model hỗ trợ tuning riêng theo từng bucket horizon (xem
    # benchmark/tune_params.py::tune_model_bucketed). ARIMA/LSTM không có
    # khái niệm bucket nên giữ False (dùng tune_model() thường).
    SUPPORTS_HORIZON_BUCKETS = True

    # Nhãn vị trí bucket — ỔN ĐỊNH bất kể horizon thực tế là bao nhiêu (vd
    # horizon=56 → bucket "far" là (15,56); horizon=28 (tuning) → (15,28)).
    # Dùng nhãn thay vì (lo,hi) chính xác để bucket_overrides tune được ở
    # 1 horizon (vd 28, dùng để tuning) vẫn áp dụng đúng vị trí khi model
    # chạy thật với horizon khác (vd 56).
    BUCKET_LABELS = ["near", "mid", "far"]

    DEFAULT_PARAMS = {
        "horizon": {
            "type": "int", "default": 28, "min": 1, "max": 56,
            "label": "Horizon (ngày)", "help": "Số ngày cần dự báo",
        },
        "n_estimators": {
            "type": "int", "default": 800, "min": 50, "max": 2000,
            "tuning_range": {"min": 400, "max": 1500},
            "label": "Số cây (n_estimators)",
            "help": "Số lượng cây boosting. Nhiều hơn = chính xác hơn nhưng chậm hơn",
        },
        "learning_rate": {
            "type": "float", "default": 0.05, "min": 0.001, "max": 0.5,
            "step": 0.001,
            "tuning_range": {"min": 0.01, "max": 0.15},
            "label": "Learning rate",
            "help": "Tốc độ học. Nhỏ hơn = cần nhiều cây hơn nhưng thường tổng quát hóa tốt hơn",
        },
        "num_leaves": {
            "type": "int", "default": 511, "min": 4, "max": 4095,
            "tuning_range": {"min": 127, "max": 2047},
            "label": "Số lá (num_leaves)",
            "help": "Độ phức tạp mỗi cây. M5 top solution dùng 2047",
        },
        "max_depth": {
            "type": "int", "default": 8, "min": 3, "max": 15,
            "tuning_range": {"min": 4, "max": 12},
            "label": "Max depth",
            "help": "Độ sâu tối đa mỗi cây (đã bỏ tùy chọn '-1 = không giới hạn' "
                    "để tránh làm méo không gian tìm kiếm của Optuna)",
        },
        "min_child_samples": {
            "type": "int", "default": 1000, "min": 1, "max": 5000,
            "tuning_range": {"min": 100, "max": 4095},
            "label": "Min samples per leaf",
            "help": "Số mẫu tối thiểu mỗi lá. Chỉ có hiệu lực TRỰC TIẾP nếu tắt "
                    "'Tự động điều chỉnh' bên dưới — nếu bật, giá trị này chỉ là "
                    "sàn tối thiểu, có thể bị nâng lên cho series bán chậm.",
        },
        "auto_min_child_samples": {
            # v6: vẫn giữ cơ chế auto nhưng trong Global model, heuristic
            # tính trên TOÀN BỘ dữ liệu store (trung bình zero_ratio/mean_sales
            # của tất cả items) — phản ánh đặc tính chung của store.
            "type": "bool", "default": True, "tunable": False,
            "label": "Tự động điều chỉnh theo series",
            "help": "Series bán chậm/thưa tự nâng min_child_samples (chống học "
                    "thuộc lòng nhiễu). Series bán đều giữ nguyên giá trị bạn chọn.",
        },
        "tweedie_variance_power": {
            # v6: Optuna tự chọn Poisson vs Tweedie (xem tune_params.py
            # _suggest_params_v6). UI vẫn cho chỉnh tay.
            "type": "float", "default": 1.0, "min": 1.0, "max": 1.9,
            "step": 0.1,
            "tuning_range": {"min": 1.0, "max": 1.5},
            "label": "Tweedie variance power",
            "help": "1.0=Poisson, nhạy với spike nhỏ (khuyến nghị mặc định cho M5 "
                    "vì zero ratio cao). 1.9=chịu đựng long-tail tốt hơn.",
        },
        "subsample": {
            "type": "float", "default": 0.8, "min": 0.1, "max": 1.0,
            "step": 0.05,
            "tuning_range": {"min": 0.6, "max": 1.0},
            "label": "Row subsample",
            "help": "Tỷ lệ rows dùng cho mỗi cây",
        },
        "colsample_bytree": {
            "type": "float", "default": 0.8, "min": 0.1, "max": 1.0,
            "step": 0.05,
            "tuning_range": {"min": 0.6, "max": 1.0},
            "label": "Feature subsample",
            "help": "Tỷ lệ features dùng cho mỗi cây",
        },
    }

    def __init__(self):
        if not _LGBM_AVAILABLE:
            raise ImportError("LightGBM chưa được cài đặt. Chạy: pip install lightgbm")
        self._models:    dict[tuple[int, int], object] = {}
        self._buckets:   list[tuple[int, int]]          = []
        self._train:     pd.DataFrame     = pd.DataFrame()
        self._last_date: pd.Timestamp     = None
        self._horizon:   int              = 28
        self._full_df:   pd.DataFrame     = None  # inject từ bên ngoài trước fit()
        self._full_indexed: pd.DataFrame  = None  # cache — xem _ensure_full_df_index()
        self._snap_dates: pd.DatetimeIndex = None  # cache — xem _ensure_full_df_index()
        self._is_global: bool             = False  # v6: True nếu load từ pretrained
        self._global_feature_cols: list[str] = []  # v6: feature list từ metadata

    # ------------------------------------------------------------------
    # v6: Load pretrained model — dự báo tức thì, KHÔNG cần fit()
    # ------------------------------------------------------------------

    @classmethod
    def load_pretrained(cls, store_id: str) -> "LgbmForecaster":
        """
        Load model pretrained cho 1 store — dùng trong API serving (v6).
        Model đã train offline bởi benchmark/train_store_models.py.
        Trả về LgbmForecaster instance sẵn sàng predict (skip fit).

        Raises FileNotFoundError nếu chưa train offline cho store này.
        """
        if not _LGBM_AVAILABLE:
            raise ImportError("LightGBM chưa được cài đặt.")

        metadata_path = PRETRAINED_DIR / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Chưa có pretrained models. Chạy: python -m benchmark.train_store_models"
            )

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        store_meta = metadata.get("stores", {}).get(store_id)
        if not store_meta:
            raise FileNotFoundError(
                f"Chưa có pretrained model cho store '{store_id}'. "
                f"Chạy: python -m benchmark.train_store_models"
            )

        instance = cls()
        instance._is_global = True
        instance._horizon = store_meta.get("horizon", 14)
        instance._global_feature_cols = store_meta.get("feature_cols", GLOBAL_MODEL_FEATURE_COLS)

        # Load từng bucket booster
        for bucket_info in store_meta.get("buckets", []):
            lo, hi = bucket_info["lo"], bucket_info["hi"]
            model_path = PRETRAINED_DIR / bucket_info["file"]
            if not model_path.exists():
                raise FileNotFoundError(f"Model file không tồn tại: {model_path}")
            booster = lgb.Booster(model_file=str(model_path))
            instance._models[(lo, hi)] = booster

        instance._buckets = list(instance._models.keys())
        return instance

    @staticmethod
    def has_pretrained(store_id: str) -> bool:
        """Kiểm tra store đã có pretrained model chưa (dùng bởi forecast.py
        để quyết định load pretrained hay fallback về train local)."""
        metadata_path = PRETRAINED_DIR / "metadata.json"
        if not metadata_path.exists():
            return False
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            return store_id in metadata.get("stores", {})
        except (json.JSONDecodeError, OSError):
            return False

    @staticmethod
    def _extract_hierarchy(item_id: str) -> tuple[str, str]:
        """Extract cat_id, dept_id từ item_id. Ví dụ:
        'FOODS_3_246' → cat_id='FOODS', dept_id='FOODS_3'
        'HOBBIES_1_140' → cat_id='HOBBIES', dept_id='HOBBIES_1'
        """
        parts = item_id.split("_")
        cat_id = parts[0]                    # FOODS, HOBBIES, HOUSEHOLD
        dept_id = f"{parts[0]}_{parts[1]}"   # FOODS_3, HOBBIES_1, etc.
        return cat_id, dept_id

    @staticmethod
    def _add_hierarchy_cols(df: pd.DataFrame) -> pd.DataFrame:
        """Thêm cột cat_id, dept_id từ item_id vào DataFrame."""
        if "item_id" not in df.columns:
            return df
        parts = df["item_id"].str.split("_", expand=True)
        df["cat_id"] = parts[0]
        df["dept_id"] = parts[0] + "_" + parts[1]
        return df

    # ------------------------------------------------------------------
    # Fit — direct-like: train 1 model riêng cho mỗi bucket horizon
    # ------------------------------------------------------------------

    def fit(self, train: pd.DataFrame, params: dict[str, Any]) -> None:
        # ⚠️ QUAN TRỌNG: phải pop 2 key này TRƯỚC khi gọi merge_params/
        # validate_params — validate_params() REBUILD dict hoàn toàn từ
        # self.DEFAULT_PARAMS.items(), nên bất kỳ key nào không có trong
        # schema (như "bucket_overrides", "_tune_bucket_only") sẽ bị ÂM
        # THẦM XOÁ MẤT nếu để lọt vào đó.
        bucket_overrides = params.pop("bucket_overrides", {}) or {}
        tune_bucket_only = params.pop("_tune_bucket_only", None)
        global_mode      = params.pop("_global_mode", False)

        params = self.merge_params(params)
        params = self.validate_params(params)

        self._horizon   = params.pop("horizon", 14)
        self._is_global = global_mode

        if global_mode:
            # ── v6 Global: train trên DataFrame GỘP nhiều series ──────────
            train = train.sort_values(["item_id", "date"]).reset_index(drop=True).copy()
        else:
            train = train.sort_values("date").reset_index(drop=True).copy()

        self._last_date  = train["date"].max()

        # ── Feature engineered tính trực tiếp ở đây (xem changelog v5) ──────
        if global_mode:
            # Global: tính lag1_max7_ratio THEO TỪNG series (groupby item_id)
            train["lag1_max7_ratio"] = (
                (train["lag_1"] / train["rolling_max_7"].clip(lower=_RATIO_EPS))
                .clip(upper=_RATIO_CAP)
                .fillna(0.0)
            )
            train["is_day_before_snap"] = (
                train.groupby("item_id")["snap"].shift(-1).fillna(0).astype(int)
            )
            # Thêm categorical hierarchy
            train = self._add_hierarchy_cols(train)
        else:
            train["lag1_max7_ratio"] = (
                (train["lag_1"] / train["rolling_max_7"].clip(lower=_RATIO_EPS))
                .clip(upper=_RATIO_CAP)
                .fillna(0.0)
            )
            # snap NGÀY MAI — exogenous, biết trước, không leak (giống snap_yesterday)
            train["is_day_before_snap"] = train["snap"].shift(-1).fillna(0).astype(int)

        self._train = train

        # bucket_overrides: {"near": {n_estimators, learning_rate, ...}, "mid": {...}, "far": {...}}
        # Do Optuna tuning RIÊNG cho mỗi bucket sinh ra (xem tune_model_bucketed
        # trong benchmark/tune_params.py). Nếu KHÔNG có (vd chế độ manual, hoặc
        # model chưa tune riêng bucket) → mọi bucket dùng CHUNG params như cũ
        # (backward compatible với v5 gốc).
        #
        # tune_bucket_only: (lo, hi) — CHỈ dùng nội bộ bởi tune_params.py để
        # train ĐÚNG 1 bucket khi đang tuning riêng lẻ (tiết kiệm thời gian —
        # không cần train cả 3 bucket chỉ để đánh giá 1 bucket). KHÔNG dùng ở
        # production/forecast bình thường (giá trị None).

        # ── min_child_samples: auto theo đặc tính series hoặc giữ nguyên ────
        train_sales_arr = train["sales"].fillna(0).to_numpy()

        def _resolve_bucket_params(label: str) -> tuple[dict, int]:
            """Gộp params CHUNG + override riêng của bucket `label` (nếu có)."""
            merged = {**params, **bucket_overrides.get(label, {})}
            if merged.get("auto_min_child_samples", True):
                mcs = self._resolve_min_child_samples(
                    merged.get("min_child_samples", 20), train_sales_arr
                )
            else:
                mcs = merged.get("min_child_samples", 20)
            return merged, mcs

        # ── Xác định feature cols dùng để train ─────────────────────────────
        if global_mode:
            feature_cols_for_train = GLOBAL_MODEL_FEATURE_COLS
            cat_feature_names = GLOBAL_CATEGORICAL_COLS
        else:
            feature_cols_for_train = MODEL_FEATURE_COLS
            cat_feature_names = []

        # ── Train 1 model riêng cho mỗi bucket (direct-like) ────────────────
        self._buckets = [tune_bucket_only] if tune_bucket_only else _make_horizon_buckets(self._horizon)
        self._models  = {}

        for idx, (lo, hi) in enumerate(self._buckets):
            label = self.BUCKET_LABELS[idx] if idx < len(self.BUCKET_LABELS) else f"bucket{idx}"
            bucket_params, min_child_samples = _resolve_bucket_params(label)

            X_bucket, y_bucket = self._build_bucket_training_set(
                train, lo, hi, feature_cols=feature_cols_for_train
            )
            if X_bucket is None:
                continue

            model = lgb.LGBMRegressor(
                objective              = "tweedie",
                tweedie_variance_power = bucket_params.get("tweedie_variance_power", 1.0),
                n_estimators           = bucket_params["n_estimators"],
                learning_rate          = bucket_params["learning_rate"],
                num_leaves             = bucket_params["num_leaves"],
                max_depth              = bucket_params["max_depth"],
                min_child_samples      = min_child_samples,
                subsample              = bucket_params["subsample"],
                colsample_bytree       = bucket_params["colsample_bytree"],
                random_state           = 42,
                verbose                = -1,
                n_jobs                 = -1,
            )
            # v6: truyền categorical_feature cho Global model
            fit_kwargs = {}
            if cat_feature_names:
                fit_kwargs["categorical_feature"] = cat_feature_names
            model.fit(X_bucket, y_bucket, **fit_kwargs)
            self._models[(lo, hi)] = model

        if not self._models:
            raise RuntimeError(
                "Không train được model nào cho bất kỳ bucket horizon nào — "
                "kiểm tra lại độ dài dữ liệu train (quá ngắn so với horizon?)."
            )

    def _build_bucket_training_set(
        self, train: pd.DataFrame, lo: int, hi: int,
        feature_cols: list[str] | None = None,
    ) -> tuple[pd.DataFrame, pd.Series] | tuple[None, None]:
        """
        Direct-like training set cho 1 bucket [lo, hi]: với mỗi h trong
        bucket, target = sales(t + h - 1) (dùng shift(-(h-1))), feature =
        đúng feature tại thời điểm t (không đổi) + horizon_step = h. Gộp
        (concat) tất cả h trong bucket để train 1 model chung — model học
        được quan hệ giữa horizon_step và mức độ/decay của dự báo.

        v6: `feature_cols` cho phép chọn GLOBAL_MODEL_FEATURE_COLS (có
        item_id/dept_id/cat_id) hoặc MODEL_FEATURE_COLS (local, như cũ).
        """
        if feature_cols is None:
            feature_cols = MODEL_FEATURE_COLS

        # Tách feature cols KHÔNG gồm horizon_step (thêm sau) và categorical
        base_feat_cols = [c for c in feature_cols if c != HORIZON_STEP_COL]
        cat_cols = [c for c in GLOBAL_CATEGORICAL_COLS if c in base_feat_cols]
        num_cols = [c for c in base_feat_cols if c not in cat_cols]

        is_global = self._is_global or any(c in base_feat_cols for c in GLOBAL_CATEGORICAL_COLS)

        X_parts, y_parts = [], []

        if is_global and "item_id" in train.columns:
            # v6 Global: shift THEO TỪNG item_id để target không bị trộn giữa
            # các series khác nhau trong cùng DataFrame gộp.
            for h in range(lo, hi + 1):
                y_h = train.groupby("item_id")["sales"].shift(-(h - 1))
                valid = y_h.notna()
                if valid.sum() == 0:
                    continue
                X_h = train.loc[valid, base_feat_cols].copy()
                X_h[HORIZON_STEP_COL] = h
                X_parts.append(X_h)
                y_parts.append(y_h[valid])
        else:
            # Local (v5 compat): shift trên toàn bộ DataFrame (1 series)
            for h in range(lo, hi + 1):
                y_h = train["sales"].shift(-(h - 1))
                valid = y_h.notna()
                if valid.sum() == 0:
                    continue
                X_h = train.loc[valid, base_feat_cols].copy()
                X_h[HORIZON_STEP_COL] = h
                X_parts.append(X_h)
                y_parts.append(y_h[valid])

        if not X_parts:
            return None, None

        X_bucket = pd.concat(X_parts, ignore_index=True)[feature_cols]
        # Convert numeric cols to float32, keep categoricals as-is
        for col in X_bucket.columns:
            if col in cat_cols:
                X_bucket[col] = X_bucket[col].astype("category")
            else:
                X_bucket[col] = X_bucket[col].fillna(0).astype("float32")
        y_bucket = pd.concat(y_parts, ignore_index=True).fillna(0).astype("float32")
        return X_bucket, y_bucket

    # ------------------------------------------------------------------
    # Feature importance — mức độ quan trọng + mô tả chức năng từng feature
    # ------------------------------------------------------------------

    def get_feature_importance(self, top_n: int = 15) -> dict[str, Any]:
        """
        Trả về mức độ quan trọng của từng feature (theo 'gain' — tổng mức
        giảm loss mà feature đó đóng góp, thường phản ánh đúng "sức nặng"
        thực tế hơn 'split' — chỉ đếm số lần được dùng để tách nhánh).

        Vì mỗi bucket horizon (xem changelog v5) có 1 model riêng, importance
        được tính RIÊNG cho từng bucket rồi CHUẨN HOÁ VỀ % (tổng=100 trong
        mỗi bucket) trước khi gộp — tránh model có scale gain khác nhau
        (vd bucket xa thường có loss nhỏ hơn/gain nhỏ hơn tuyệt đối) làm
        lệch kết quả tổng hợp. "overall" = trung bình cộng % giữa các bucket.

        Trả về:
        {
          "overall":   [{"feature", "importance_pct", "description"}, ...] (top_n, giảm dần),
          "by_bucket": {"1-7": [...], "8-14": [...], ...} (top 8 mỗi bucket),
        }
        Trả về {} nếu model chưa được fit (self._models rỗng).
        """
        if not self._models:
            return {}

        pct_by_bucket: dict[str, list[dict]] = {}
        overall_acc: dict[str, list[float]] = {f: [] for f in MODEL_FEATURE_COLS}

        for (lo, hi), model in self._models.items():
            booster = model.booster_
            gains = booster.feature_importance(importance_type="gain")
            names = booster.feature_name()

            total_gain = float(np.sum(gains))
            if total_gain <= 0:
                continue

            bucket_key = f"{lo}-{hi}"
            ranked = sorted(zip(names, gains), key=lambda x: x[1], reverse=True)

            bucket_list = []
            for feat, gain in ranked:
                pct = round(float(gain) / total_gain * 100, 2)
                overall_acc.setdefault(feat, []).append(pct)
                bucket_list.append({
                    "feature": feat,
                    "importance_pct": pct,
                    "description": FEATURE_DESCRIPTIONS.get(feat, ""),
                })
            pct_by_bucket[bucket_key] = bucket_list[:8]

        overall = [
            {
                "feature": feat,
                "importance_pct": round(float(np.mean(pcts)), 2),
                "description": FEATURE_DESCRIPTIONS.get(feat, ""),
            }
            for feat, pcts in overall_acc.items() if pcts
        ]
        overall.sort(key=lambda x: x["importance_pct"], reverse=True)

        return {
            "overall":   overall[:top_n],
            "by_bucket": pct_by_bucket,
        }

    @staticmethod
    def _resolve_min_child_samples(base_value: int, train_sales: np.ndarray) -> int:
        """
        Tự động nâng min_child_samples cho series bán chậm/thưa — chống
        model "học thuộc lòng" nhiễu trên ít dữ liệu thật. Series bán đều
        giữ nguyên giá trị người dùng/Optuna chọn (có thể rất nhỏ để bắt spike).
        """
        if len(train_sales) == 0:
            return base_value

        zero_ratio = float(np.mean(train_sales == 0))
        mean_sales = float(np.mean(train_sales))

        if zero_ratio >= 0.5 or mean_sales < 1.0:
            return max(base_value, 25)   # bán rất thưa — chống overfit nhiễu mạnh
        if zero_ratio >= 0.3:
            return max(base_value, 15)   # intermittent vừa phải
        return base_value                # regular — giữ nguyên lựa chọn của user/Optuna

    # ------------------------------------------------------------------
    # Predict — direct-like: KHÔNG đệ quy, KHÔNG cập nhật history
    # ------------------------------------------------------------------

    def predict(self, horizon: int, day_range: tuple[int, int] | None = None) -> pd.DataFrame:
        """
        day_range: (start_h, end_h) — CHỈ dùng nội bộ bởi tune_params.py khi
        cần đánh giá RIÊNG 1 bucket (vd bucket "mid"=(8,14) — chỉ cần dự báo
        đúng 7 ngày đó, không cần dự báo lại ngày 1-7). Mặc định None → dự
        báo đủ range(1, horizon+1) như hành vi gốc (production/forecast bình
        thường không đổi).
        """
        if not self._models:
            raise RuntimeError("Model chưa được train. Gọi fit() trước.")

        start_h, end_h = day_range if day_range else (1, horizon)

        # "Origin" feature (lag/rolling/...) tính 1 LẦN từ dữ liệu THẬT —
        # không có giá trị dự báo nào được nạp lại → không sai số cộng dồn.
        origin_row = self._build_origin_sales_features(self._train)

        results = []
        for h in range(start_h, end_h + 1):
            next_date = self._last_date + pd.Timedelta(days=h)

            row = dict(origin_row)
            row.update(self._build_calendar_price_row(next_date))
            row[HORIZON_STEP_COL] = h

            model = self._model_for_step(h)
            X   = pd.DataFrame([row])[MODEL_FEATURE_COLS].fillna(0).astype("float32")
            raw = max(0.0, float(model.predict(X)[0]))

            # v6: BỎ round() — trả về raw float để giảm sai số RMSSE
            results.append({"date": next_date.strftime("%Y-%m-%d"), "forecast": raw})

        return pd.DataFrame(results)

    def predict_series(
        self, item_id: str, series_train: pd.DataFrame,
        horizon: int, day_range: tuple[int, int] | None = None,
    ) -> pd.DataFrame:
        """
        v6 Global: dự báo cho 1 item cụ thể bằng pretrained Store-Level model.
        Khác với predict() (local, 1 series = toàn bộ train data), method này
        cần item_id để:
          1. Lọc đúng series trong train data để tính origin features
          2. Thêm item_id/dept_id/cat_id vào feature vector cho Global model

        series_train: DataFrame của ĐÚNG 1 series (đã filter theo item_id+store_id)
        """
        if not self._models:
            raise RuntimeError("Model chưa được load. Gọi load_pretrained() trước.")

        start_h, end_h = day_range if day_range else (1, horizon)

        # Lưu tạm last_date và train cho series cụ thể
        series_train = series_train.sort_values("date").reset_index(drop=True)
        last_date = series_train["date"].max()

        # Origin features tính từ series cụ thể (KHÔNG gộp)
        origin_row = self._build_origin_sales_features(series_train)

        # Hierarchy identifiers cho item này
        cat_id, dept_id = self._extract_hierarchy(item_id)

        results = []
        for h in range(start_h, end_h + 1):
            next_date = last_date + pd.Timedelta(days=h)

            row = dict(origin_row)
            row.update(self._build_calendar_price_row_for_series(next_date, series_train))
            row[HORIZON_STEP_COL] = h

            # Thêm categorical features
            row["item_id"] = item_id
            row["dept_id"] = dept_id
            row["cat_id"]  = cat_id

            model = self._model_for_step(h)

            # Xây feature vector theo thứ tự đúng
            feature_cols = self._global_feature_cols or GLOBAL_MODEL_FEATURE_COLS
            X = pd.DataFrame([row])
            for col in feature_cols:
                if col not in X.columns:
                    X[col] = 0
            X = X[feature_cols]

            # Convert categorical cols
            for col in GLOBAL_CATEGORICAL_COLS:
                if col in X.columns:
                    X[col] = X[col].astype("category")

            # Convert numeric cols
            for col in X.columns:
                if col not in GLOBAL_CATEGORICAL_COLS:
                    X[col] = X[col].fillna(0).astype("float32")

            raw = max(0.0, float(model.predict(X)[0]))
            results.append({"date": next_date.strftime("%Y-%m-%d"), "forecast": raw})

        return pd.DataFrame(results)

    def _model_for_step(self, h: int):
        for (lo, hi), model in self._models.items():
            if lo <= h <= hi:
                return model
        # Fallback: horizon vượt quá các bucket đã train (không nên xảy ra
        # vì _make_horizon_buckets luôn phủ hết [1, self._horizon])
        last_bucket = max(self._models.keys(), key=lambda b: b[1])
        return self._models[last_bucket]

    def _build_calendar_price_row_for_series(
        self, next_date: pd.Timestamp, series_train: pd.DataFrame,
    ) -> dict:
        """
        v6: Variant of _build_calendar_price_row dùng cho predict_series().
        Tra cứu calendar/price từ _full_df (nếu có) HOẶC fallback từ
        series_train (dữ liệu của 1 series). Logic giống _build_calendar_price_row
        nhưng dùng series_train cho sell_price fallback thay vì self._train.
        """
        # Tạm gán self._train để _build_calendar_price_row dùng được
        orig_train = self._train
        self._train = series_train
        result = self._build_calendar_price_row(next_date)
        self._train = orig_train
        return result

    # ------------------------------------------------------------------
    # Feature builders — PHẢI khớp 1-1 với m5-pipeline/src/features/*.py
    # (trừ 2 engineered feature + horizon_step, tính riêng trong file này)
    # ------------------------------------------------------------------

    def _build_origin_sales_features(self, history: pd.DataFrame) -> dict:
        """
        Feature phụ thuộc LỊCH SỬ SALES — tính 1 LẦN tại gốc (train_end),
        dùng CHUNG cho mọi ngày dự báo trong direct-like design (xem v5).
        Không phụ thuộc next_date vì đây là "trạng thái đã biết" tại thời
        điểm dự báo, không phải trạng thái tại ngày tương lai cụ thể.
        """
        sales_hist = history["sales"].fillna(0).to_numpy()
        row = {}

        for w in LAG_WINDOWS:
            row[f"lag_{w}"] = float(sales_hist[-w]) if len(sales_hist) >= w else 0.0

        for w in ROLLING_MEAN_WINDOWS:
            window = sales_hist[-w:] if len(sales_hist) >= w else sales_hist
            row[f"rolling_mean_{w}"] = float(np.mean(window)) if len(window) else 0.0

        for w in ROLLING_STD_WINDOWS:
            window = sales_hist[-w:] if len(sales_hist) >= w else sales_hist
            row[f"rolling_std_{w}"] = float(np.std(window, ddof=1)) if len(window) > 1 else 0.0

        for w in ROLLING_MINMAX_WINDOWS:
            window = sales_hist[-w:] if len(sales_hist) >= w else sales_hist
            row[f"rolling_max_{w}"] = float(np.max(window)) if len(window) else 0.0
            row[f"rolling_min_{w}"] = float(np.min(window)) if len(window) else 0.0

        row["days_since_last_sale"] = self._days_since_flag(sales_hist > 0)
        row["consecutive_zero"]     = self._run_length_zero(sales_hist)
        
        window56 = sales_hist[-56:] if len(sales_hist) >= 56 else sales_hist
        median56 = float(np.median(window56)) if len(window56) else 0.0
        mean56 = row.get("rolling_mean_56", 0.0)
        row["ratio_mean_56"] = float(mean56 / median56) if median56 > 0 else 1.0

        # lag1_max7_ratio dùng lag_1 (đã biết) — KHÔNG dùng sales hiện tại
        # (xem changelog v5 về lý do sửa so với đề xuất gốc để tránh leak)
        rolling_max_7 = row.get("rolling_max_7", 0.0)
        lag_1 = row.get("lag_1", 0.0)
        ratio = lag_1 / max(rolling_max_7, _RATIO_EPS)
        row["lag1_max7_ratio"] = float(min(ratio, _RATIO_CAP))

        return row

    def _build_calendar_price_row(self, next_date: pd.Timestamp) -> dict:
        """
        Feature EXOGENOUS — biết trước, phụ thuộc next_date cụ thể (KHÔNG
        phụ thuộc lịch sử sales). Tính riêng cho từng ngày dự báo vì mỗi
        ngày có lịch/giá/SNAP khác nhau, dù không còn đệ quy sales.
        """
        row = {}

        row["day_of_week"]    = int(next_date.weekday())
        row["month"]          = int(next_date.month)
        row["is_weekend"]     = int(next_date.weekday() >= 5)
        row["week_of_year"]   = int(next_date.isocalendar()[1])
        row["quarter"]        = int((next_date.month - 1) // 3 + 1)
        row["day_of_month"]   = int(next_date.day)
        row["is_month_start"] = int(next_date.is_month_start)
        row["is_month_end"]   = int(next_date.is_month_end)

        row["is_holiday"] = self._lookup(next_date, "is_holiday", 0)
        row["snap"]       = self._lookup(next_date, "snap", 0)

        prev_date = next_date - pd.Timedelta(days=1)
        row["snap_yesterday"] = self._lookup(prev_date, "snap", 0)
        row["snap_last7"] = int(sum(
            self._lookup(next_date - pd.Timedelta(days=d), "snap", 0)
            for d in range(1, 8)
        ))
        row["days_until_next_snap"] = self._days_until_next_snap(next_date)
        # Mới (v5): SNAP ngày mai — biết trước, không leak
        row["is_day_before_snap"] = self._lookup(next_date + pd.Timedelta(days=1), "snap", 0)

        sell_price = self._lookup(
            next_date, "sell_price",
            float(self._train["sell_price"].iloc[-1])
        )
        row["sell_price"] = sell_price
        price_prev1 = self._lookup(prev_date, "sell_price", sell_price)
        price_prev7 = self._lookup(next_date - pd.Timedelta(days=7), "sell_price", sell_price)
        row["price_change"]   = sell_price - price_prev1
        row["price_change_7"] = sell_price - price_prev7

        price_window_28 = [
            self._lookup(next_date - pd.Timedelta(days=d), "sell_price", sell_price)
            for d in range(0, 28)
        ]
        rolling_price_28 = float(np.mean(price_window_28)) if price_window_28 else sell_price
        row["price_ratio"]             = (sell_price / rolling_price_28) if rolling_price_28 else 1.0
        row["days_since_price_change"] = self._days_since_price_change(next_date, sell_price)

        return row

    # -- helpers --

    def _ensure_full_df_index(self) -> None:
        """
        Xây dựng index tra cứu 1 LẦN DUY NHẤT (lazy, cache lại) — sửa bug
        hiệu năng nghiêm trọng: bản trước `_lookup()` quét TOÀN BỘ DataFrame
        bằng boolean mask (`full_df[full_df["date"]==date]`, O(n)) MỖI LẦN
        gọi. `_days_until_next_snap()` gọi `_lookup()` tới 9999 lần trong
        trường hợp xấu (không tìm thấy SNAP tương lai) → tổng cộng có thể
        quét DataFrame hàng chục nghìn lần CHỈ CHO 1 NGÀY dự báo (đo thực tế:
        65,713 lần quét cho 14 ngày ≈ 44s CHỈ RIÊNG hàm này). Sau khi sửa:
          - `_lookup()` dùng `.at[date, col]` trên DataFrame đã index theo
            date → O(1)/O(log n) thay vì O(n).
          - `_days_until_next_snap()` dùng mảng ngày SNAP đã sort sẵn +
            `searchsorted` (nhị phân) → O(log n) MỘT LẦN thay vì loop tới
            9999 lần gọi `_lookup`.
        """
        if self._full_indexed is not None:
            return
        if self._full_df is None:
            self._full_indexed = pd.DataFrame()
            self._snap_dates = pd.DatetimeIndex([])
            return

        self._full_indexed = self._full_df.set_index("date").sort_index()
        if "snap" in self._full_indexed.columns:
            self._snap_dates = self._full_indexed.index[
                self._full_indexed["snap"] == 1
            ].sort_values()
        else:
            self._snap_dates = pd.DatetimeIndex([])

    def _lookup(self, date: pd.Timestamp, col: str, default):
        """Tra cứu giá trị calendar/price từ full_df — O(1)/O(log n), xem
        `_ensure_full_df_index()` để biết lý do đổi từ boolean-mask scan."""
        self._ensure_full_df_index()
        if (
            not self._full_indexed.empty
            and col in self._full_indexed.columns
            and date in self._full_indexed.index
        ):
            val = self._full_indexed.at[date, col]
            if isinstance(val, pd.Series):   # phòng trường hợp trùng index date
                val = val.iloc[0]
            if not pd.isna(val):
                return type(default)(val)
        return default

    def _days_until_next_snap(self, next_date: pd.Timestamp) -> int:
        """O(log n) — tìm ngày SNAP gần nhất >= next_date bằng binary search
        trên mảng ngày SNAP đã sort sẵn, thay vì loop tới 9999 lần lookup."""
        self._ensure_full_df_index()
        if len(self._snap_dates) == 0:
            return NO_FUTURE_SNAP_SENTINEL
        idx = self._snap_dates.searchsorted(next_date)
        if idx >= len(self._snap_dates):
            return NO_FUTURE_SNAP_SENTINEL
        return int((self._snap_dates[idx] - next_date).days)

    def _days_since_price_change(self, next_date: pd.Timestamp, current_price: float) -> int:
        for d in range(0, 365):
            past = self._lookup(
                next_date - pd.Timedelta(days=d + 1), "sell_price", current_price
            )
            if past != current_price:
                return d
        return 365

    @staticmethod
    def _days_since_flag(flag_hist: np.ndarray) -> int:
        """Số ngày kể từ lần True gần nhất trong lịch sử."""
        true_idx = np.where(flag_hist)[0]
        if len(true_idx) == 0:
            return int(len(flag_hist) + 1)
        return int(len(flag_hist) - 1 - true_idx[-1])

    @staticmethod
    def _run_length_zero(sales_hist: np.ndarray) -> int:
        """Độ dài chuỗi 0 liên tiếp tính từ cuối lịch sử."""
        run = 0
        for v in sales_hist[::-1]:
            if v == 0:
                run += 1
            else:
                break
        return int(run)