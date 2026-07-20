"""
M5 v6: Offline Training Script cho Store-Level Global Models

Script này sẽ:
1. Đọc best_params.json (từ Optuna tuning) cho model 'lgbm'.
2. Lặp qua 10 stores (CA_1..4, TX_1..3, WI_1..3).
3. Với mỗi store, load TOÀN BỘ dữ liệu của store đó (~3,000 items, ~6M dòng).
4. Khởi tạo LgbmForecaster ở chế độ Global (`_global_mode=True`),
   train 1 model riêng (với 2-3 horizon buckets).
5. Lưu booster (LightGBM) vào `models/pretrained/lgbm_store_{store_id}_{bucket}.txt`.
6. Lưu metadata (bucket ranges, feature_cols, horizon, date) vào `metadata.json`.

Chạy: python -m benchmark.train_store_models
"""

import os
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

import pandas as pd
try:
    import lightgbm as lgb
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False

from backend.services.data_service import DataService
from backend.services.tuning_service import load_best_entry_for_model
from backend.models.lgbm_model import LgbmForecaster

_BASE = Path(__file__).resolve().parent.parent
PRETRAINED_DIR = _BASE / "models" / "pretrained"

STORES = [
    "CA_1", "CA_2", "CA_3", "CA_4",
    "TX_1", "TX_2", "TX_3",
    "WI_1", "WI_2", "WI_3"
]

def ensure_pretrained_dir():
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)

def load_best_params() -> dict:
    """Load bộ params tốt nhất từ best_params.json, hoặc trả về empty dict (model sẽ dùng default)."""
    entry = load_best_entry_for_model("lgbm")
    
    if not entry or not entry.get("params"):
        print("CANH BAO: Chua co best_params.json cho lgbm. Se su dung DEFAULT_PARAMS cua model.")
        return {}
        
    # LgbmForecaster cần dict params truyền vào có dạng giống lúc truyền qua API, 
    # trong đó nếu tuning theo bucket thì cần có khoá bucket_overrides.
    # Logic nạp này giống hệt trong forecast.py
    params = {}
    if entry.get("mode") == "per_bucket":
        bucket_overrides = {
            label: info["params"]
            for label, info in entry.get("bucket_overrides", {}).items()
            if info.get("params")
        }
        if bucket_overrides:
            params = {"bucket_overrides": bucket_overrides}
    else:
        params = dict(entry.get("params", {}))
    
    print(f"Da load best_params: {params}")
    return params

def train_store(store_id: str, data_svc: DataService, params: dict, horizon: int) -> dict:
    """
    Train 1 model cho 1 store. Trả về metadata cho store này.
    """
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Dang lay du lieu cho store {store_id}...")
    t0 = time.time()
    
    # Load toàn bộ dữ liệu của 1 store (~6M dòng)
    df = data_svc.get_store_data(store_id)
    
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Load xong {len(df):,} dong. Mat {time.time()-t0:.1f}s.")
    
    if df.empty:
        print(f"BO QUA store {store_id} vi khong co du lieu.")
        return None

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Bat dau train model...")
    t1 = time.time()
    
    forecaster = LgbmForecaster()
    # Kích hoạt chế độ Global (tự động extract cat_id/dept_id, concat features)
    run_params = {**params, "horizon": horizon, "_global_mode": True}
    
    # Train (tự động chia bucket bên trong fit)
    forecaster.fit(df, run_params)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Train xong {len(forecaster._buckets)} buckets. Mat {time.time()-t1:.1f}s.")
    
    # Lưu model từng bucket
    store_metadata = {
        "horizon": horizon,
        "feature_cols": getattr(forecaster, "_global_feature_cols", []), 
        "buckets": []
    }
    
    if not store_metadata["feature_cols"]:
        # Fallback lấy danh sách mặc định nếu chưa gán
        from backend.models.lgbm_model import GLOBAL_MODEL_FEATURE_COLS
        store_metadata["feature_cols"] = GLOBAL_MODEL_FEATURE_COLS

    for (lo, hi), model in forecaster._models.items():
        filename = f"lgbm_store_{store_id}_{lo}_{hi}.txt"
        filepath = PRETRAINED_DIR / filename
        model.booster_.save_model(str(filepath))
        
        store_metadata["buckets"].append({
            "lo": lo,
            "hi": hi,
            "file": filename
        })
        
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Da luu store {store_id} ({(time.time()-t0)/60:.1f} phut).")
    return store_metadata

def main():
    parser = argparse.ArgumentParser(description="Train Offline Store-Level Global Models")
    parser.add_argument("--horizon", type=int, default=28, help="Horizon để train (vd: 14, 28)")
    parser.add_argument("--stores", type=str, default="ALL", help="Danh sách store cách nhau bằng dấu phẩy (vd: CA_1,TX_2) hoặc ALL")
    args = parser.parse_args()

    if not _LGBM_AVAILABLE:
        print("LỖI: LightGBM chưa được cài đặt.")
        return

    ensure_pretrained_dir()
    
    stores_to_train = STORES if args.stores == "ALL" else [s.strip() for s in args.stores.split(",")]
    
    print(f"=== M5 v6: OFFLINE TRAINING ===")
    print(f"Danh sach stores: {stores_to_train}")
    print(f"Horizon: {args.horizon}")
    print(f"Thu muc luu: {PRETRAINED_DIR}")
    print(f"=================================\n")

    data_svc = DataService()
    params = load_best_params()
    
    # Đọc metadata hiện có (nếu có) để cập nhật thay vì ghi đè mất các store khác
    metadata_file = PRETRAINED_DIR / "metadata.json"
    metadata = {"updated_at": "", "stores": {}}
    if metadata_file.exists():
        try:
            with open(metadata_file, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception as e:
            print(f"Loi doc metadata.json: {e}. Se tao moi.")
            
    total_start = time.time()
    
    for store_id in stores_to_train:
        store_meta = train_store(store_id, data_svc, params, args.horizon)
        if store_meta:
            metadata["stores"][store_id] = store_meta
            metadata["updated_at"] = datetime.now().isoformat()
            
            # Ghi metadata lại sau mỗi store (đề phòng crash giữa chừng)
            with open(metadata_file, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)

    total_time = (time.time() - total_start) / 60
    print(f"\n=== HOAN THANH. Tong thoi gian: {total_time:.1f} phut ===")

if __name__ == "__main__":
    main()
