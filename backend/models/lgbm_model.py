import os
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Any
from .base import BaseForecaster

_BASE = Path(__file__).resolve().parent.parent.parent
PRETRAINED_DIR = _BASE / "models" / "pretrained"
SUB_DIR = PRETRAINED_DIR / "sub"
FEAT_DIR = _BASE / "m5-pipeline" / "data" / "processed" / "kaggle"

try:
    import lightgbm as lgb
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False


# Kaggle Fusion Weights — taken EXACTLY from fusion.py
# fusion.py fuses: CA_1, CA_3, CA_4, WI_1, WI_2, WI_3  (store + state)
# Store-only (no state fusion): CA_2, TX_1, TX_2, TX_3
W_STORE = {
    'CA_1': 0.47035 / (0.47123 + 0.47035),   # 0.49953
    'CA_2': 1.0,                               # store-only — no fusion
    'CA_3': 0.47100 / (0.47059 + 0.47100),   # 0.50047
    'CA_4': 0.47078 / (0.47064 + 0.47078),   # 0.50075
    'TX_1': 1.0,                               # store-only — no fusion
    'TX_2': 1.0,                               # store-only — no fusion
    'TX_3': 1.0,                               # store-only — no fusion
    'WI_1': 0.47114 / (0.47114 + 0.47105),   # 0.50005
    'WI_2': 0.4696  / (0.4696  + 0.47010),   # 0.49947
    'WI_3': 0.47084 / (0.47222 + 0.47084),   # 0.49927
}

W_STATE = {
    'CA_1': 0.47123 / (0.47123 + 0.47035),   # 0.50047
    'CA_2': 0.0,                               # store-only — no fusion
    'CA_3': 0.47059 / (0.47059 + 0.47100),   # 0.49953
    'CA_4': 0.47064 / (0.47064 + 0.47078),   # 0.49925
    'TX_1': 0.0,                               # store-only — no fusion
    'TX_2': 0.0,                               # store-only — no fusion
    'TX_3': 0.0,                               # store-only — no fusion
    'WI_1': 0.47105 / (0.47114 + 0.47105),   # 0.49995
    'WI_2': 0.47010 / (0.4696  + 0.47010),   # 0.50053
    'WI_3': 0.47222 / (0.47222 + 0.47084),   # 0.50073
}


class LgbmForecaster(BaseForecaster):
    MODEL_ID = "lgbm"
    MODEL_NAME = "LightGBM Fusion (Kaggle)"
    DESCRIPTION = "13 Pretrained Models (10 Store, 3 State) with Kaggle Fusion."

    DEFAULT_PARAMS = {
        "horizon": {
            "type": "int", "default": 28, "min": 1, "max": 56,
            "label": "Horizon (ngày)"
        },
        "forecast_mode": {
            "type": "select", "default": "csv",
            "options": ["csv", "inference"],
            "label": "Chế độ chạy",
            "help": "CSV: Lookup tức thì từ kết quả Kaggle. Inference: Chạy dự báo thực (phục vụ Benchmark)."
        },
        "fusion_type": {
            "type": "select", "default": "fusion",
            "options": ["fusion", "store", "state"],
            "label": "Kết quả",
            "help": "Dùng model Store, model State hay kết hợp (Fusion)."
        }
    }

    _csv_cache = {}
    _model_cache = {}

    def __init__(self):
        if not _LGBM_AVAILABLE:
            raise ImportError("LightGBM chưa được cài đặt. Chạy: pip install lightgbm")

    @classmethod
    def has_pretrained(cls, store_id: str) -> bool:
        # Check if the .bin file exists for this store
        model_path = PRETRAINED_DIR / f"lgb_model_{store_id}_v1.bin"
        return model_path.exists()

    @classmethod
    def load_pretrained(cls, store_id: str) -> "LgbmForecaster":
        # Check model exists
        if not cls.has_pretrained(store_id):
            raise FileNotFoundError(f"Missing pretrained model for {store_id}")
        return cls()
        
    def fit(self, train: pd.DataFrame, params: dict[str, Any]) -> None:
        pass # Not used for pretrained

    def predict(self, horizon: int) -> pd.DataFrame:
        raise NotImplementedError("Use predict_series instead")

    def predict_series(
        self, item_id: str, store_id: str, horizon: int,
        param_mode: str = "csv", fusion_type: str = "fusion",
        start_date: str = "2016-05-23" # Default evaluation start date
    ) -> pd.DataFrame:
        if param_mode == "csv":
            return self._predict_csv(item_id, store_id, horizon, fusion_type, start_date)
        else:
            return self._predict_inference(item_id, store_id, horizon, start_date)
            
    def _get_csv_data(self, csv_type: str):
        if csv_type not in self._csv_cache:
            if csv_type == "fusion":
                file_path = SUB_DIR / "last_submission.csv"
            elif csv_type == "store":
                file_path = SUB_DIR / "store.csv"
            else:
                file_path = SUB_DIR / "state.csv"
                
            if not file_path.exists():
                raise FileNotFoundError(f"CSV file not found: {file_path}")
                
            # Load and index by id
            df = pd.read_csv(file_path)
            df.set_index("id", inplace=True)
            self._csv_cache[csv_type] = df
            
        return self._csv_cache[csv_type]

    def _predict_csv(self, item_id: str, store_id: str, horizon: int, fusion_type: str, start_date: str) -> pd.DataFrame:
        df = self._get_csv_data(fusion_type)
        
        # M5 competition uses _evaluation for the final 28 days (d_1942 to d_1969)
        # and _validation for the previous 28 days (d_1914 to d_1941)
        # We will try evaluation first, if we need validation we'll fall back or check both.
        # Typically the CSV submission files from Kaggle only contain F1-F28 which maps to the evaluation period.
        
        search_id = f"{item_id}_{store_id}_evaluation"
        if search_id not in df.index:
            search_id = f"{item_id}_{store_id}_validation"
            if search_id not in df.index:
                raise ValueError(f"ID {search_id} not found in {fusion_type} CSV.")
                
        row = df.loc[search_id]
        
        results = []
        base_date = pd.Timestamp(start_date) - pd.Timedelta(days=1)
        
        for i in range(1, min(horizon, 28) + 1):
            next_date = base_date + pd.Timedelta(days=i)
            # Kaggle F1 to F28
            f_col = f"F{i}"
            val = float(row[f_col]) if f_col in row else 0.0
            results.append({"date": next_date.strftime("%Y-%m-%d"), "forecast": max(0.0, val)})
            
        return pd.DataFrame(results)

    def _load_model(self, model_name: str):
        if model_name not in self._model_cache:
            path = PRETRAINED_DIR / f"{model_name}.bin"
            if not path.exists():
                raise FileNotFoundError(f"Model not found: {path}")
            self._model_cache[model_name] = pickle.load(open(path, "rb"))
        return self._model_cache[model_name]

    def _predict_inference(self, item_id: str, store_id: str, horizon: int, start_date: str) -> pd.DataFrame:
        state_id = store_id.split('_')[0]
        
        # Load the precalculated PKL files
        store_test_path = FEAT_DIR / f"test_{store_id}.pkl"
        state_test_path = FEAT_DIR / f"test_{state_id}.pkl"
        
        if not store_test_path.exists() or not state_test_path.exists():
            raise FileNotFoundError(f"Test PKL not found for {store_id} or {state_id}. Please run kaggle_fe_sampling.py first.")
            
        store_df = pd.read_pickle(store_test_path)
        state_df = pd.read_pickle(state_test_path)
        
        # Filter for this specific item
        search_id = f"{item_id}_{store_id}_evaluation"
        
        # Determine the start d_xxx
        # We need the d_1914 or d_1942 based on start_date
        # M5 base: d_1 = 2011-01-29. 
        # d_1914 = 2016-04-25. 
        # d_1942 = 2016-05-23.
        start_d = 1914 if "2016-04-25" in start_date else 1942
        
        # We need historical data for rolling features, so DO NOT filter d >= start_d here!
        # test_*.pkl contains d > 1841, which is enough history.
        store_df = store_df[store_df["id"] == search_id].copy()
        state_df = state_df[state_df["id"] == search_id].copy()
        
        if store_df.empty:
            raise ValueError(f"Item {search_id} not found in test PKL.")
            
        store_model = self._load_model(f"lgb_model_{store_id}_v1")
        store_features = store_model.feature_name()
        
        w_store = W_STORE.get(store_id, 1.0)
        w_state = W_STATE.get(store_id, 0.0)
        use_fusion = w_state > 0.0  # CA_2 / TX_1/2/3 are store-only
        
        if use_fusion:
            state_model = self._load_model(f"lgb_model_{state_id}_v1")
            state_features = state_model.feature_name()
        
        results = []
        base_date = pd.Timestamp(start_date) - pd.Timedelta(days=1)
        
        ROLS_SPLIT = [[1,7], [1,14], [1,30], [1,60], [7,7], [7,14], [7,30], [7,60], [14,7], [14,14], [14,30], [14,60]]
        
        for i in range(1, min(horizon, 28) + 1):
            curr_d = start_d + i - 1
            
            mask_store = store_df['d'] == curr_d
            
            if not mask_store.any():
                break
                
            # Compute rolling features on-the-fly from historical sales
            for shift_day, roll_wind in ROLS_SPLIT:
                col_name = f'rolling_mean_tmp_{shift_day}_{roll_wind}'
                history = store_df[store_df['d'] <= (curr_d - shift_day)]['sales']
                val = float(history.tail(roll_wind).mean()) if len(history) > 0 else 0.0
                store_df.loc[mask_store, col_name] = val
                if use_fusion:
                    mask_state = state_df['d'] == curr_d
                    state_df.loc[mask_state, col_name] = val
                
            X_store = store_df[mask_store][store_features]
            pred_store = float(store_model.predict(X_store)[0])
            
            if use_fusion:
                mask_state = state_df['d'] == curr_d
                X_state = state_df[mask_state][state_features]
                pred_state = float(state_model.predict(X_state)[0])
                pred = w_store * pred_store + w_state * pred_state
            else:
                pred = pred_store  # store-only: CA_2, TX_1, TX_2, TX_3
            
            pred = max(0.0, pred)
            
            # Update sales for recursive step
            store_df.loc[mask_store, 'sales'] = pred
            if use_fusion:
                mask_state = state_df['d'] == curr_d
                state_df.loc[mask_state, 'sales'] = pred
            
            next_date = base_date + pd.Timedelta(days=i)
            results.append({"date": next_date.strftime("%Y-%m-%d"), "forecast": pred})
            
        return pd.DataFrame(results)