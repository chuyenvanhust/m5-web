import os
import sys
import json
import time
import tracemalloc
import numpy as np
import pandas as pd

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from backend.services.data_service import get_data_service
from backend.services.data_service import DataService
from backend.models.arima_model import ArimaForecaster
from backend.models.lstm_model import LstmForecaster
from backend.models.lgbm_model import LgbmForecaster

def run_pipeline():
    mode = os.getenv("BENCHMARK_MODE", "FULL_TEST")
    print(f"🏁 Đang khởi chạy quy trình kiểm thử tự động [Chế độ: {mode}]...")
    
    import os, json
    from pathlib import Path
    
    _BASE = Path(__file__).resolve().parent.parent
    
    # Đọc 100 chuỗi mẫu được duyệt từ pipeline
    selected_series_path = _BASE / "config" / "selected_series.csv"
    if not selected_series_path.exists():
        selected_series_path = _BASE / "m5-pipeline" / "config" / "selected_series.csv"
        
    series_pool = pd.read_csv(selected_series_path)
    
    if os.getenv("BENCHMARK_MODE", "QUICK") == "QUICK":
        series_pool = series_pool.head(2) # Chạy nhanh 2 chuỗi để kiểm tra tính đúng đắn
        
    # Đọc cấu hình phân tách thời gian
    folds_path = _BASE / "config" / "folds.json"
    if not folds_path.exists():
        folds_path = _BASE / "m5-pipeline" / "config" / "folds.json"
        
    with open(folds_path, "r", encoding="utf-8") as f:
        folds_list = json.load(f)
        
    db = get_data_service()
    results = []
    forecaster = LgbmForecaster() # Đồng bộ tên class
    
    for _, row in series_pool.iterrows():
        item_id = row["item_id"]
        store_id = row["store_id"]
        
        full_df = db.get_series(item_id, store_id) # Đồng bộ tên hàm
        if full_df.empty:
            continue
            
        # Đồng bộ hóa định dạng ngày để thực hiện bóc tách chính xác
        full_df['date_str'] = full_df['date'].dt.strftime("%Y-%m-%d")
            
        for fold in folds_list:
            train_data = full_df[(full_df['date_str'] >= fold['train_start']) & (full_df['date_str'] <= fold['train_end'])].copy()
            test_data = full_df[(full_df['date_str'] >= fold['test_start']) & (full_df['date_str'] <= fold['test_end'])].copy()
            
            if train_data.empty or test_data.empty:
                continue
                
            # Đo đạc tài nguyên an toàn không gây lỗi NoneType
            profile = forecaster.fit_with_profiling(train_data, params={})
            
            horizon = len(test_data)
            preds = forecaster.predict(horizon=horizon)
            
            # Ép mảng vector phẳng loại bỏ xung đột chỉ mục cấu trúc dữ liệu
            y_true_vals = test_data['sales'].values
            pred_vals = preds['forecast'].values[:len(y_true_vals)]
            
            mae = float(np.mean(np.abs(y_true_vals - pred_vals)))
            rmse = float(np.sqrt(np.mean((y_true_vals - pred_vals) ** 2)))
            
            # Tìm key phù hợp cho thời gian (thử lấy 'elapsed_time_sec', nếu không có thử 'elapsed_time', 'time_sec', mặc định là 0)
            train_time = profile.get("elapsed_time_sec") or profile.get("elapsed_time") or profile.get("time_sec") or 0.0

            # Tìm key phù hợp cho bộ nhớ RAM đỉnh (thử lấy 'peak_memory_mb', nếu không có thử 'peak_memory', mặc định là 0)
            peak_mem = profile.get("peak_memory_mb") or profile.get("peak_memory") or 0.0

            results.append({
                "item_id": item_id,
                "store_id": store_id,
                "fold_id": fold['fold'],
                "model_name": forecaster.MODEL_NAME,
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "train_time_sec": round(float(train_time), 4),
                "peak_memory_mb": round(float(peak_mem), 2)
            })
            
    output_dir = _BASE / "benchmark" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_dir / "benchmark_results.csv", index=False)
    print("✅ Quy trình kiểm thử hoàn tất thành công!")
if __name__ == "__main__":
    run_pipeline()