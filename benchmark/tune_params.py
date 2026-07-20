"""
Optuna Hyperparameter Tuning — tìm bộ tham số TỐI ƯU cho MỖI model
(ARIMA / LightGBM / LSTM) trên tập dữ liệu hiện tại, dùng WRMSSE (xấp xỉ —
xem backend/services/metrics_service.py) làm objective để MINIMIZE.

=== MỚI: Tune RIÊNG từng bucket horizon cho LightGBM ===
LightGBM (v5) dùng kiến trúc direct-like — 3 model riêng cho 3 khoảng
horizon (near=1-7, mid=8-14, far=15+, xem backend/models/lgbm_model.py).
TRƯỚC ĐÂY: cả 3 bucket dùng CHUNG 1 bộ tham số do Optuna tìm — không hợp
lý vì near cần nhạy với spike gần gốc (min_child_samples nhỏ, learning_rate
cao), còn far cần tổng quát hoá tốt hơn (tránh overfit vào nhiễu xa gốc).
NAY: `tune_model_bucketed()` chạy 3 Optuna study ĐỘC LẬP (1 study/bucket),
mỗi study chỉ train/đánh giá ĐÚNG bucket đó (nhanh hơn train cả 3 bucket
mỗi trial), rồi lưu kết quả vào `bucket_overrides` — `lgbm_model.py::fit()`
đọc field này và áp dụng ĐÚNG bộ tham số cho từng bucket khi forecast thật.
ARIMA/LSTM không có khái niệm bucket nên vẫn dùng `tune_model()` (1 bộ
tham số chung, như cũ).

Khác với benchmark/run_benchmark.py (so sánh CPU/RAM/tốc độ giữa các model
với tham số MẶC ĐỊNH), script này CHỈ tối ưu ĐỘ CHÍNH XÁC (WRMSSE) của
TỪNG model riêng biệt, trên 1 tập con series + folds nhỏ hơn (để tuning đủ
nhanh), rồi lưu kết quả vào benchmark/results/best_params.json.

Sau khi chạy xong, người dùng có thể:
  - Ở trang Forecast (frontend)  : chọn "Dùng tham số tối ưu" — backend đọc
    best_params.json qua backend/services/tuning_service.py.
  - Chạy lại benchmark có so sánh: BENCHMARK_PARAM_MODE=optimal python -m
    benchmark.run_benchmark (xem run_benchmark.py).

Chạy:
    python -m benchmark.tune_params
        # mặc định: tune cả 3 model, 20 trials/bucket (lgbm) hoặc 20
        # trials (arima/lstm), 10 series, 2 folds

    TUNE_MODELS=lgbm python -m benchmark.tune_params
        # chỉ tune 1 model (models cách nhau bởi dấu phẩy)

    TUNE_N_TRIALS=50 TUNE_N_SERIES=20 TUNE_N_FOLDS=3 python -m benchmark.tune_params

Lưu ý về thời gian chạy: với LightGBM, tổng số lần fit+predict ~
3 (bucket) × n_trials × n_series × n_folds — GẤP 3 lần so với tune 1 bộ
tham số chung, NHƯNG mỗi lần fit chỉ train 1 bucket (nhanh hơn train cả 3
bucket cùng lúc), nên tổng thời gian tăng ít hơn 3 lần trong thực tế. Nên
bắt đầu với bộ nhỏ (5-10 series, 2 folds, 15-20 trials/bucket) để có kết
quả trong vài chục phút, rồi tăng dần nếu cần chính xác hơn.

Model không có tham số tunable (vd ARIMA — chỉ có "horizon" trong
DEFAULT_PARAMS) sẽ được ghi nhận với params={} và bỏ qua Optuna, KHÔNG báo lỗi.
"""
import os
import sys
import json
import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import optuna

sys.path.append(str(Path(__file__).resolve().parent.parent))
optuna.logging.set_verbosity(optuna.logging.WARNING)

from backend.services.data_service import get_data_service
from backend.services.metrics_service import compute_point_metrics, weighted_rmsse
from backend.services.tuning_service import save_best_params
from backend.models.arima_model import ArimaForecaster
from backend.models.lgbm_model import LgbmForecaster

MODEL_REGISTRY = {
    "arima": ArimaForecaster,
    "lgbm":  LgbmForecaster,
}

_BASE = Path(__file__).resolve().parent.parent

# Seed cố định cho việc random sample series — đảm bảo tuning có thể lặp lại
# (reproducible) giữa các lần chạy với cùng n_series. Đổi qua TUNE_SEED nếu
# muốn thử với tập con khác.
DEFAULT_SEED = 42

# Khoảng horizon ĐẠI DIỆN dùng để tuning riêng từng bucket (near/mid/far) —
# xem LgbmForecaster.BUCKET_LABELS. "far" chọn (15,28) làm đại diện; ở
# production, bucket "far" thực tế có thể dài hơn (vd 15-56 nếu horizon=56)
# nhưng vẫn dùng ĐÚNG bộ tham số đã tune ở đây theo VỊ TRÍ (index trong danh
# sách bucket), không theo range ngày chính xác — đây là 1 xấp xỉ hợp lý vì
# việc tune trên toàn bộ dải horizon dài hơn sẽ tốn thời gian không cần
# thiết mà không chắc cho kết quả khác biệt đáng kể.
TUNE_BUCKET_DEFS = [(1, 7), (8, 14), (15, 28)]


# ── Data loading helpers ─────────────────────────────────────────────────────

def _load_series_pool(n_series: int, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """
    Đọc selected_series.csv (100 series đã stratified sẵn theo demand_type —
    xem báo cáo pipeline: 25 intermittent zero_ratio>=0.3, 75 regular, trải
    đều 3 category FOODS/HOBBIES/HOUSEHOLD).

    QUAN TRỌNG: dùng RANDOM SAMPLE (seed cố định) thay vì .head(n_series).
    Thứ tự các dòng trong file KHÔNG đảm bảo interleave đều giữa các
    category — vd 10 dòng đầu của file thực tế là 8 FOODS + 2 HOBBIES + 0
    HOUSEHOLD. Nếu dùng .head(n) thì n_series nhỏ (vd 10) sẽ bỏ sót hẳn 1
    category, khiến bộ tham số tối ưu chỉ khớp tốt cho nhóm series xuất
    hiện trong subset đó (thường là overfit về 1 category/demand_type),
    KHÔNG đại diện cho toàn bộ 100 series đã được sample cẩn thận.
    """
    path = _BASE / "config" / "selected_series.csv"
    if not path.exists():
        path = _BASE / "m5-pipeline" / "config" / "selected_series.csv"
    if not path.exists():
        raise FileNotFoundError("Không tìm thấy selected_series.csv")

    pool = pd.read_csv(path)
    if n_series >= len(pool):
        return pool

    return pool.sample(n=n_series, random_state=seed).reset_index(drop=True)


def _load_folds(n_folds: int) -> list[dict]:
    """
    Đọc folds.json (8 fold walk-forward, xem báo cáo pipeline mục 3.5).

    QUAN TRỌNG: rải đều các fold ĐƯỢC CHỌN theo thời gian (dùng
    np.linspace trên chỉ số fold) thay vì luôn lấy `folds[:n_folds]`.
    Lấy tuần tự từ đầu nghĩa là n_folds=2 sẽ LUÔN LUÔN là Fold 1–2
    (2016-03-01 → 2016-03-28) — bỏ qua hoàn toàn biến động ở các fold sau
    (Fold 5–8, tháng 4–6, gần giai đoạn back-to-school theo EDA). Rải đều
    giúp bộ tham số tối ưu không bị "học vẹt" theo đúng 1 giai đoạn hẹp.
    """
    path = _BASE / "config" / "folds.json"
    if not path.exists():
        path = _BASE / "m5-pipeline" / "config" / "folds.json"
    if not path.exists():
        raise FileNotFoundError("Không tìm thấy folds.json")

    with open(path, "r", encoding="utf-8") as f:
        folds = json.load(f)

    if n_folds >= len(folds):
        return folds

    # Chỉ số rải đều từ fold đầu đến fold cuối (bao gồm cả 2 đầu mút)
    raw_indices = np.linspace(0, len(folds) - 1, n_folds)
    indices = sorted(set(int(round(i)) for i in raw_indices))

    # np.round có thể gây trùng chỉ số (làm tròn về cùng 1 fold) khi
    # n_folds gần bằng len(folds) — bổ sung tuần tự cho đủ n_folds
    i = 0
    while len(indices) < n_folds and i < len(folds):
        if i not in indices:
            indices.append(i)
        i += 1

    indices = sorted(indices)[:n_folds]
    return [folds[i] for i in indices]


def _load_fold_pairs(n_pairs: int) -> list[dict]:
    """
    Ghép các fold LIÊN TIẾP (fold[i], fold[i+1]) thành 1 "extended fold" 28
    ngày test — CẦN THIẾT để đánh giá bucket "far" (15-28): mỗi fold gốc
    trong folds.json CHỈ CÓ ĐÚNG 14 NGÀY test (xem báo cáo pipeline mục 3.5
    — "test window dịch 14 ngày mỗi fold"), không đủ dài để đánh giá dự báo
    tới tận ngày thứ 28. Ghép 2 fold liền kề (test_end của fold trước = 1
    ngày trước test_start của fold sau) cho ra đúng 28 ngày test liên tục,
    với train_end GIỮ NGUYÊN là train_end của fold ĐẦU (gốc dự báo không đổi).

    Rải đều các cặp được chọn theo thời gian (giống _load_folds), thay vì
    luôn lấy các cặp đầu tiên.
    """
    path = _BASE / "config" / "folds.json"
    if not path.exists():
        path = _BASE / "m5-pipeline" / "config" / "folds.json"
    if not path.exists():
        raise FileNotFoundError("Không tìm thấy folds.json")

    with open(path, "r", encoding="utf-8") as f:
        folds = json.load(f)

    pairs = []
    for i in range(len(folds) - 1):
        a, b = folds[i], folds[i + 1]
        a_end   = pd.Timestamp(a["test_end"])
        b_start = pd.Timestamp(b["test_start"])
        if (b_start - a_end).days == 1:   # thật sự liên tiếp, không có khoảng hở
            pairs.append({
                "fold":        f"{a.get('fold', a.get('fold_id'))}+{b.get('fold', b.get('fold_id'))}",
                "train_start": a["train_start"],
                "train_end":   a["train_end"],
                "test_start":  a["test_start"],
                "test_end":    b["test_end"],
            })

    if not pairs:
        return []
    if n_pairs >= len(pairs):
        return pairs

    raw_indices = np.linspace(0, len(pairs) - 1, n_pairs)
    indices = sorted(set(int(round(i)) for i in raw_indices))
    i = 0
    while len(indices) < n_pairs and i < len(pairs):
        if i not in indices:
            indices.append(i)
        i += 1

    indices = sorted(indices)[:n_pairs]
    return [pairs[i] for i in indices]


# ── Optuna search space từ DEFAULT_PARAMS của model ─────────────────────────

def _suggest_params(trial: optuna.Trial, schema: dict) -> dict:
    """
    Sinh 1 bộ params từ param schema của model (đã loại 'horizon' và các
    param có `tunable: False` — xem lgbm_model.py: `auto_min_child_samples`
    là quyết định cấu trúc dựa trên heuristic, KHÔNG phải hyperparameter
    liên tục nên bị loại khỏi không gian tìm kiếm để tránh lãng phí trial).

    Dùng `tuning_range` (nếu model khai báo) THAY VÌ `min`/`max` — cho phép
    range UI (để user thử nghiệm thủ công) RỘNG hơn range Optuna THỰC SỰ
    tìm kiếm (hẹp, thực tế hơn) — xem lgbm_model.py DEFAULT_PARAMS để biết
    lý do thu hẹp từng tham số.
    """
    params = {}
    for key, meta in schema.items():
        if not meta.get("tunable", True):
            continue
        ptype = meta.get("type")
        bounds = meta.get("tuning_range", meta)
        lo, hi = bounds.get("min", meta.get("min")), bounds.get("max", meta.get("max"))

        if ptype == "int":
            params[key] = trial.suggest_int(key, lo, hi)
        elif ptype == "float":
            params[key] = trial.suggest_float(key, lo, hi, step=meta.get("step"))
        elif ptype == "select":
            params[key] = trial.suggest_categorical(key, meta.get("options", []))
        elif ptype == "bool":
            params[key] = trial.suggest_categorical(key, [True, False])
        # type khác (nếu có trong tương lai) — bỏ qua, dùng default của model
        
    # v6: Tweedie/Poisson auto-select cho LightGBM
    if "tweedie_variance_power" in schema:
        obj_type = trial.suggest_categorical("objective", ["poisson", "tweedie"])
        if obj_type == "tweedie":
            meta = schema["tweedie_variance_power"]
            bounds = meta.get("tuning_range", meta)
            params["tweedie_variance_power"] = trial.suggest_float(
                "tweedie_variance_power", bounds.get("min"), bounds.get("max"), step=meta.get("step")
            )
        else:
            params["tweedie_variance_power"] = 1.0  # Poisson
            
    return params


# ── Objective evaluation: fit+predict trên toàn bộ series × fold ────────────

def _evaluate_params(
    model_cls,
    params: dict,
    full_dfs: dict,
    folds: list[dict],
    weight_by_fold: dict,
) -> Optional[float]:
    """
    Fit + predict `model_cls` với `params` trên mọi tổ hợp (series × fold)
    đã cache sẵn trong `full_dfs`/`weight_by_fold`. Trả về WRMSSE trung bình
    (xấp xỉ Level-12, xem metrics_service.weighted_rmsse), hoặc None nếu
    KHÔNG tổ hợp nào chạy được (toàn bộ lỗi).
    """
    rmsse_by_key: dict = {}
    weight_by_key: dict = {}

    for fold in folds:
        fold_id = fold.get("fold", fold.get("fold_id"))
        fold_weights = weight_by_fold.get(fold_id, {})

        for (item_id, store_id), full_df in full_dfs.items():
            train_data = full_df[
                (full_df["date_str"] >= fold["train_start"]) &
                (full_df["date_str"] <= fold["train_end"])
            ].copy()
            test_data = full_df[
                (full_df["date_str"] >= fold["test_start"]) &
                (full_df["date_str"] <= fold["test_end"])
            ].copy()
            if train_data.empty or test_data.empty:
                continue

            key = (item_id, store_id, fold_id)
            weight_by_key[key] = fold_weights.get((item_id, store_id), 0.0)

            try:
                forecaster = model_cls()
                forecaster._full_df = full_df
                run_params = {**params, "horizon": len(test_data)}
                forecaster.fit(train_data, run_params)
                preds = forecaster.predict(len(test_data))

                y_true = test_data["sales"].tolist()
                y_pred = preds["forecast"].tolist()
                train_sales = train_data["sales"].fillna(0).tolist()
                metrics = compute_point_metrics(y_true, y_pred, train_series=train_sales)
                rmsse_by_key[key] = metrics.get("rmsse")
            except Exception:
                rmsse_by_key[key] = None

    return weighted_rmsse(rmsse_by_key, weight_by_key)


def _evaluate_bucket_params(
    model_cls,
    params: dict,
    lo: int,
    hi: int,
    full_dfs: dict,
    folds: list[dict],
    weight_by_fold: dict,
) -> Optional[float]:
    """
    Giống `_evaluate_params` nhưng CHỈ train/đánh giá ĐÚNG 1 bucket (lo,hi)
    — dùng `_tune_bucket_only` + `day_range` (xem lgbm_model.py) để model
    KHÔNG train 2 bucket còn lại (tiết kiệm thời gian đáng kể so với train
    cả 3 bucket chỉ để lấy điểm của 1 bucket).

    y_true lấy đúng slice ngày [lo,hi] (1-indexed) trong test_data — với
    bucket "far", `folds` truyền vào phải là fold ĐÃ GHÉP (xem
    `_load_fold_pairs`) vì 1 fold gốc chỉ có 14 ngày, không đủ tới ngày 28.
    """
    rmsse_by_key: dict = {}
    weight_by_key: dict = {}

    for fold in folds:
        fold_id = fold.get("fold", fold.get("fold_id"))
        fold_weights = weight_by_fold.get(fold_id, {})

        for (item_id, store_id), full_df in full_dfs.items():
            train_data = full_df[
                (full_df["date_str"] >= fold["train_start"]) &
                (full_df["date_str"] <= fold["train_end"])
            ].copy()
            test_data = full_df[
                (full_df["date_str"] >= fold["test_start"]) &
                (full_df["date_str"] <= fold["test_end"])
            ].copy()

            if train_data.empty or len(test_data) < hi:
                continue   # test window không đủ dài để đánh giá tới ngày `hi`

            key = (item_id, store_id, fold_id)
            weight_by_key[key] = fold_weights.get((item_id, store_id), 0.0)

            try:
                forecaster = model_cls()
                forecaster._full_df = full_df
                run_params = {**params, "horizon": hi, "_tune_bucket_only": (lo, hi)}
                forecaster.fit(train_data, run_params)
                preds = forecaster.predict(hi, day_range=(lo, hi))

                y_true = test_data["sales"].iloc[lo - 1: hi].tolist()
                y_pred = preds["forecast"].tolist()
                train_sales = train_data["sales"].fillna(0).tolist()
                metrics = compute_point_metrics(y_true, y_pred, train_series=train_sales)
                rmsse_by_key[key] = metrics.get("rmsse")
            except Exception:
                rmsse_by_key[key] = None

    return weighted_rmsse(rmsse_by_key, weight_by_key)


def _evaluate_global_params(
    model_cls,
    params: dict,
    lo: int,
    hi: int,
    full_dfs: dict,
    folds: list[dict],
    weight_by_fold: dict,
) -> Optional[float]:
    """
    v6 Global Mini: Đánh giá params trên dữ liệu GỘP của tất cả series trong `full_dfs`.
    Chỉ gọi `model.fit()` ĐÚNG 1 LẦN cho mỗi fold trên Dataframe gộp.
    Sau đó dự báo và tính WRMSSE cho TỪNG series.
    """
    rmsse_by_key: dict = {}
    weight_by_key: dict = {}

    for fold in folds:
        fold_id = fold.get("fold", fold.get("fold_id"))
        fold_weights = weight_by_fold.get(fold_id, {})

        # Gộp toàn bộ train_data của tất cả series
        train_parts = []
        test_dfs = {}
        for (item_id, store_id), full_df in full_dfs.items():
            train_data = full_df[
                (full_df["date_str"] >= fold["train_start"]) &
                (full_df["date_str"] <= fold["train_end"])
            ].copy()
            test_data = full_df[
                (full_df["date_str"] >= fold["test_start"]) &
                (full_df["date_str"] <= fold["test_end"])
            ].copy()

            if train_data.empty or len(test_data) < hi:
                continue

            train_parts.append(train_data)
            test_dfs[(item_id, store_id)] = (train_data, test_data)

        if not train_parts:
            continue

        global_train_df = pd.concat(train_parts, ignore_index=True)

        try:
            forecaster = model_cls()
            # Full df gộp không cần thiết vì _global_mode tự lo hierarchy, nhưng có thể truyền rỗng
            forecaster._full_df = pd.DataFrame() 
            
            run_params = {
                **params, 
                "horizon": hi, 
                "_tune_bucket_only": (lo, hi),
                "_global_mode": True  # Kích hoạt Global mode trong fit()
            }
            
            # Fit 1 LẦN DUY NHẤT trên dữ liệu gộp
            forecaster.fit(global_train_df, run_params)

            # Dự báo và tính điểm cho từng series
            for (item_id, store_id), (train_data, test_data) in test_dfs.items():
                key = (item_id, store_id, fold_id)
                weight_by_key[key] = fold_weights.get((item_id, store_id), 0.0)
                
                preds = forecaster.predict_series(item_id, train_data, hi, day_range=(lo, hi))

                y_true = test_data["sales"].iloc[lo - 1: hi].tolist()
                y_pred = preds["forecast"].tolist()
                train_sales = train_data["sales"].fillna(0).tolist()
                metrics = compute_point_metrics(y_true, y_pred, train_series=train_sales)
                rmsse_by_key[key] = metrics.get("rmsse")
                
        except Exception as e:
            # Lỗi train model → đánh dấu fail cho tất cả series trong fold này
            print(f"Lỗi fold {fold_id}: {e}")
            for (item_id, store_id) in test_dfs.keys():
                key = (item_id, store_id, fold_id)
                rmsse_by_key[key] = None

    return weighted_rmsse(rmsse_by_key, weight_by_key)


# ── Tune 1 model (dùng chung params cho toàn bộ horizon — arima/lstm) ───────

def tune_model(
    model_id: str, n_trials: int, n_series: int, n_folds: int,
    seed: int = DEFAULT_SEED,
) -> dict:
    model_cls = MODEL_REGISTRY[model_id]
    schema = model_cls.DEFAULT_PARAMS
    tunable = {
        k: v for k, v in schema.items()
        if k != "horizon" and v.get("tunable", True)
    }

    print(f"\n🔧 Tuning {model_cls.MODEL_NAME} ({model_id}) — "
          f"{len(tunable)} tham số tunable, {n_trials} trials, "
          f"{n_series} series (random, seed={seed}) × {n_folds} folds (rải đều)")

    if not tunable:
        # FIX: trước đây trả về wrmsse=None ngay lập tức — khiến model này
        # (vd ARIMA) KHÔNG THỂ so sánh được với LightGBM/LSTM trong
        # best_params.json (không biết ARIMA "đạt chuẩn" hay chưa). Không có
        # tham số để Optuna tune KHÔNG có nghĩa là không đo được WRMSSE —
        # vẫn chạy 1 lượt _evaluate_params() với DEFAULT_PARAMS (params={})
        # trên đúng series/fold pool để có 1 con số WRMSSE baseline, dùng
        # _evaluate_params() (đường dẫn CHUNG với các model khác) để đảm
        # bảo công thức tính giống hệt nhau.
        db = get_data_service()
        series_pool = _load_series_pool(n_series, seed=seed)
        folds = _load_folds(n_folds)
        picked_fold_ids = [f.get("fold", f.get("fold_id")) for f in folds]

        full_dfs = {}
        for _, row in series_pool.iterrows():
            df = db.get_series(row["item_id"], row["store_id"])
            if not df.empty:
                df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
                full_dfs[(row["item_id"], row["store_id"])] = df

        baseline_wrmsse = None
        if full_dfs:
            pairs = list(full_dfs.keys())
            weight_by_fold = {}
            for fold in folds:
                fold_id = fold.get("fold", fold.get("fold_id"))
                weight_by_fold[fold_id] = db.get_series_weights_batch(pairs, fold["train_end"])
            baseline_wrmsse = _evaluate_params(model_cls, {}, full_dfs, folds, weight_by_fold)

        entry = {
            "params":   {},
            "wrmsse":   baseline_wrmsse,
            "n_trials": 0,
            "n_series": len(full_dfs),
            "n_folds":  len(folds),
            "seed":     seed,
            "fold_ids": picked_fold_ids,
            "note":     "Không có tham số tunable ngoài 'horizon' — WRMSSE đo bằng "
                        "DEFAULT_PARAMS (không qua Optuna) để vẫn so sánh được với "
                        "các model khác.",
            "tuned_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        save_best_params(model_id, entry)
        status = f"WRMSSE (mặc định) = {baseline_wrmsse}" if baseline_wrmsse is not None else "không đo được"
        print(f"   ⚠️  {model_id}: không có tham số để tune Optuna — {status}.")
        return entry

    db = get_data_service()
    series_pool = _load_series_pool(n_series, seed=seed)
    folds = _load_folds(n_folds)

    # Log rõ series/fold nào được chọn — dễ kiểm tra tính đại diện (vd còn
    # thiếu hẳn 1 category hay chỉ tập trung 1 giai đoạn thời gian hẹp)
    picked_pairs_str = ", ".join(f"{r.item_id}/{r.store_id}" for r in series_pool.itertuples())
    picked_fold_ids   = [f.get("fold", f.get("fold_id")) for f in folds]
    print(f"       Series đã chọn: {picked_pairs_str}")
    print(f"       Fold đã chọn:   {picked_fold_ids}")

    # ── Cache dữ liệu 1 lần cho tất cả trials (KHÔNG đọc lại DuckDB mỗi trial) ──
    full_dfs = {}
    for _, row in series_pool.iterrows():
        df = db.get_series(row["item_id"], row["store_id"])
        if not df.empty:
            df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
            full_dfs[(row["item_id"], row["store_id"])] = df

    if not full_dfs:
        print(f"   ❌ {model_id}: không có dữ liệu cho series_pool, bỏ qua.")
        return {"params": {}, "wrmsse": None, "n_trials": 0,
                "note": "Không tìm thấy dữ liệu series.",
                "tuned_at": datetime.datetime.now().isoformat(timespec="seconds")}

    pairs = list(full_dfs.keys())
    weight_by_fold = {}
    for fold in folds:
        fold_id = fold.get("fold", fold.get("fold_id"))
        weight_by_fold[fold_id] = db.get_series_weights_batch(pairs, fold["train_end"])

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, tunable)
        score = _evaluate_params(model_cls, params, full_dfs, folds, weight_by_fold)
        if score is None:
            raise optuna.TrialPruned()
        return score

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    if not study.best_trials:
        print(f"   ❌ {model_id}: mọi trial đều lỗi, không tìm được tham số.")
        entry = {"params": {}, "wrmsse": None, "n_trials": len(study.trials),
                  "note": "Tất cả trials đều lỗi/pruned.",
                  "tuned_at": datetime.datetime.now().isoformat(timespec="seconds")}
        save_best_params(model_id, entry)
        return entry

    entry = {
        "params":   study.best_params,
        "wrmsse":   round(study.best_value, 4),
        "n_trials": len(study.trials),
        "n_series": len(full_dfs),
        "n_folds":  len(folds),
        "seed":     seed,          # để tái lập đúng tập series đã sample
        "fold_ids": picked_fold_ids,
        "tuned_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    save_best_params(model_id, entry)
    print(f"   ✅ {model_id}: WRMSSE tốt nhất = {entry['wrmsse']} "
          f"với params = {entry['params']}")
    return entry


# ── Tune RIÊNG từng bucket (near/mid/far) — model có SUPPORTS_HORIZON_BUCKETS ──

def tune_model_bucketed(
    model_id: str, n_trials: int, n_series: int, n_folds: int,
    seed: int = DEFAULT_SEED,
) -> dict:
    """
    Tune RIÊNG 1 bộ tham số cho MỖI bucket horizon (near/mid/far — xem
    LgbmForecaster.BUCKET_LABELS), thay vì 1 bộ tham số DÙNG CHUNG cho cả 3
    như `tune_model()`. Mỗi bucket có 1 Optuna study ĐỘC LẬP — near cần
    nhạy với spike gần gốc, far cần tổng quát hoá tốt hơn (tránh overfit
    vào nhiễu xa gốc dự báo), nên không có lý do gì bắt chúng dùng chung
    n_estimators/learning_rate/...

    Bucket "far" (15-28) cần fold ĐÃ GHÉP 2 fold liên tiếp (mỗi fold gốc
    chỉ có 14 ngày test — xem `_load_fold_pairs`).

    Thời gian ước tính ~ 3 × n_trials × n_series × n_folds × (thời gian fit
    1 bucket — THƯỜNG NHANH HƠN fit cả 3 bucket cùng lúc, vì mỗi trial giờ
    chỉ train 1 LGBMRegressor thay vì 2-3).
    """
    model_cls = MODEL_REGISTRY[model_id]
    schema = model_cls.DEFAULT_PARAMS
    tunable = {
        k: v for k, v in schema.items()
        if k != "horizon" and v.get("tunable", True)
    }
    bucket_labels = model_cls.BUCKET_LABELS

    print(f"\n🔧 Tuning RIÊNG từng bucket cho {model_cls.MODEL_NAME} ({model_id}) — "
          f"{len(tunable)} tham số tunable / bucket, {n_trials} trials / bucket, "
          f"{n_series} series (seed={seed})")

    db = get_data_service()
    series_pool = _load_series_pool(n_series, seed=seed)
    folds       = _load_folds(n_folds)
    fold_pairs  = _load_fold_pairs(n_folds)

    picked_pairs_str = ", ".join(f"{r.item_id}/{r.store_id}" for r in series_pool.itertuples())
    print(f"       Series đã chọn: {picked_pairs_str}")
    print(f"       Fold (near/mid): {[f.get('fold', f.get('fold_id')) for f in folds]}")
    print(f"       Fold-pair (far): {[f['fold'] for f in fold_pairs]}")

    full_dfs = {}
    for _, row in series_pool.iterrows():
        df = db.get_series(row["item_id"], row["store_id"])
        if not df.empty:
            df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
            full_dfs[(row["item_id"], row["store_id"])] = df

    if not full_dfs:
        print(f"   ❌ {model_id}: không có dữ liệu cho series_pool, bỏ qua.")
        return {}

    pairs = list(full_dfs.keys())
    weight_by_fold = {}
    for fold in folds + fold_pairs:
        fold_id = fold.get("fold", fold.get("fold_id"))
        weight_by_fold[fold_id] = db.get_series_weights_batch(pairs, fold["train_end"])

    bucket_overrides = {}
    for idx, (lo, hi) in enumerate(TUNE_BUCKET_DEFS):
        label = bucket_labels[idx] if idx < len(bucket_labels) else f"bucket{idx}"
        use_folds = fold_pairs if label == "far" else folds

        if not use_folds:
            print(f"   ⚠️  Bucket '{label}' ({lo}-{hi}): không đủ fold hợp lệ, bỏ qua.")
            continue

        def objective(trial: optuna.Trial, _lo=lo, _hi=hi, _folds=use_folds) -> float:
            params = _suggest_params(trial, tunable)
            score = _evaluate_global_params(model_cls, params, _lo, _hi, full_dfs, _folds, weight_by_fold)
            if score is None:
                raise optuna.TrialPruned()
            return score

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        if not study.best_trials:
            print(f"   ❌ Bucket '{label}' ({lo}-{hi}): mọi trial đều lỗi.")
            bucket_overrides[label] = {
                "params": {}, "wrmsse": None, "n_trials": len(study.trials),
                "range": f"{lo}-{hi}", "note": "Tất cả trials đều lỗi/pruned.",
            }
            continue

        bucket_overrides[label] = {
            "params":   study.best_params,
            "wrmsse":   round(study.best_value, 4),
            "n_trials": len(study.trials),
            "range":    f"{lo}-{hi}",
        }
        print(f"   ✅ Bucket '{label}' ({lo}-{hi}): WRMSSE = {bucket_overrides[label]['wrmsse']} "
              f"với params = {bucket_overrides[label]['params']}")

    entry = {
        "mode":             "per_bucket",   # đánh dấu để forecast.py biết cách đọc
        "bucket_overrides": bucket_overrides,
        "n_series":         len(full_dfs),
        "n_folds":          len(folds),
        "seed":             seed,
        "tuned_at":         datetime.datetime.now().isoformat(timespec="seconds"),
    }
    save_best_params(model_id, entry)
    return entry


# ── Entrypoint ───────────────────────────────────────────────────────────────

def run_tuning():
    models_env = os.getenv("TUNE_MODELS", "")
    model_ids = (
        [m.strip() for m in models_env.split(",") if m.strip()]
        or list(MODEL_REGISTRY.keys())
    )

   
    n_trials = 30
    n_series = 100
    n_folds  = 4
    seed     = int(os.getenv("TUNE_SEED", str(DEFAULT_SEED)))

    print(f"🏁 Bắt đầu Optuna tuning cho models: {model_ids} "
          f"(n_trials={n_trials}, n_series={n_series} [random seed={seed}], "
          f"n_folds={n_folds} [rải đều])")

    for model_id in model_ids:
        if model_id not in MODEL_REGISTRY:
            print(f"⚠️  Model '{model_id}' không tồn tại trong registry, bỏ qua.")
            continue
        model_cls = MODEL_REGISTRY[model_id]
        try:
            if getattr(model_cls, "SUPPORTS_HORIZON_BUCKETS", False):
                # LightGBM (direct-like, 3 bucket) — tune RIÊNG mỗi bucket
                # thay vì 1 bộ tham số dùng chung cho cả 3 (xem changelog).
                tune_model_bucketed(model_id, n_trials, n_series, n_folds, seed=seed)
            else:
                # ARIMA/LSTM — không có khái niệm bucket, tune như cũ.
                tune_model(model_id, n_trials, n_series, n_folds, seed=seed)
        except Exception as e:
            print(f"❌ Lỗi khi tune '{model_id}': {e}")

    print(f"\n✅ Hoàn tất tuning — kết quả ghi vào benchmark/results/best_params.json")


if __name__ == "__main__":
    run_tuning()