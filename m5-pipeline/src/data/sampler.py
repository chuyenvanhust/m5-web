# sampler.py
"""
Stratified sampling 100 series từ sampling_profile.csv
→ config/selected_series.csv

Stratification:
    Bước 1: chia theo demand_type (regular / intermittent)
    Bước 2: trong mỗi nhóm, chia cv thành 3 tertiles (low/mid/high)
            và mean_sales thành 3 tertiles
    Bước 3: sample proportionally từ mỗi stratum
    Bước 4: đảm bảo 20-30 series intermittent trong 100

random_state = 42
"""
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR     = PROJECT_ROOT / "config"

N_SERIES       = 100
RANDOM_STATE   = 42
MIN_INTERMITTENT = 20
MAX_INTERMITTENT = 30

def stratified_sample(profile: pd.DataFrame, n_series: int = 100, n_intermittent: int = 25) -> pd.DataFrame:
    """
    Stratified sampling từ sampling_profile.

    Parameters
    ----------
    profile : DataFrame từ sampling_profile.csv
    n_series : Tổng số lượng series cần lấy
    n_intermittent : Số lượng series intermittent cần lấy (còn lại là regular)

    Returns
    -------
    selected : DataFrame với n_series rows chứa cột item_id, store_id
    """
    profile = profile.dropna(subset=['cv']).copy()

    profile['cv_tertile'] = pd.qcut(
        profile['cv'], q=3,
        labels=['low','mid','high'],
        duplicates='drop'
    )
    profile['mean_tertile'] = pd.qcut(
        profile['mean_sales'], q=3,
        labels=['low','mid','high'],
        duplicates='drop'
    )

    regular      = profile[profile['demand_type'] == 'regular']
    intermittent = profile[profile['demand_type'] == 'intermittent']

    N_INTERMITTENT = n_intermittent
    N_REGULAR      = n_series - N_INTERMITTENT
    intermittent = intermittent.copy()
    intermittent['stratum'] = intermittent['cv_tertile'].astype(str)
    inter_counts = intermittent['stratum'].value_counts()
    inter_props  = (inter_counts / inter_counts.sum() * N_INTERMITTENT).round().astype(int)
    
    diff = N_INTERMITTENT - inter_props.sum()
    if diff != 0:
        inter_props[inter_props.idxmax()] += diff

    selected_inter = (
        intermittent
        .groupby('stratum', group_keys=False)
        .apply(
            lambda x: x.sample(
                n=min(inter_props.get(x.name, 0), len(x)),
                random_state=RANDOM_STATE
            ),
            include_groups=False
        )
    )

    
    regular = regular.copy()
    regular['stratum'] = (
        regular['cv_tertile'].astype(str) + '_' +
        regular['mean_tertile'].astype(str)
    )
    reg_counts = regular['stratum'].value_counts()
    reg_props  = (reg_counts / reg_counts.sum() * N_REGULAR).round().astype(int)
    
    diff = N_REGULAR - reg_props.sum()
    if diff != 0:
        reg_props[reg_props.idxmax()] += diff

    selected_reg = (
        regular
        .groupby('stratum', group_keys=False)
        .apply(
            lambda x: x.sample(
                n=min(reg_props.get(x.name, 0), len(x)),
                random_state=RANDOM_STATE
            ),
            include_groups=False
        )
    )

    selected = pd.concat(
        [selected_inter, selected_reg]
    )[['item_id','store_id']].reset_index(drop=True)

    n_inter = selected.merge(
        profile[['item_id','store_id','demand_type']],
        on=['item_id','store_id']
    )['demand_type'].eq('intermittent').sum()

    print(f"Generated sample of size {n_series} with {n_inter} intermittent.")

    return selected

def run_sample():
    """
    1. Đọc sampling_profile.csv
    2. Generate config/selected_series.csv (100 series, 25 intermittent)
    3. Generate config/selected_series_1000.csv (1000 series, 650 intermittent)
    """
    profile = pd.read_csv(DATA_PROCESSED / "sampling_profile.csv")
    
    # 100 series (cũ)
    selected_100 = stratified_sample(profile, n_series=100, n_intermittent=25)
    selected_100.to_csv(CONFIG_DIR / "selected_series.csv", index=False)
    print("\n--- Phân phối 100 series ---")
    print(profile.merge(selected_100, on=['item_id', 'store_id'])['demand_type'].value_counts())

    # 1000 series (mới, tỉ lệ 35/65 theo yêu cầu, 65% intermittent, 35% regular)
    selected_1000 = stratified_sample(profile, n_series=1000, n_intermittent=650)
    selected_1000.to_csv(CONFIG_DIR / "selected_series_1000.csv", index=False)
    print("\n--- Phân phối 1000 series ---")
    print(profile.merge(selected_1000, on=['item_id', 'store_id'])['demand_type'].value_counts())

if __name__ == "__main__":
    run_sample()