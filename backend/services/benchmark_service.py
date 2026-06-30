import os
import sys
import subprocess
import pandas as pd
import numpy as np

class BenchmarkService:
    def __init__(self, results_path="benchmark/results/benchmark_results.csv"):
        self.results_path = results_path

    def get_all_results(self):
        if not os.path.exists(self.results_path):
            return []
        df = pd.read_csv(self.results_path)
        return df.replace({np.nan: None}).to_dict(orient="records")

    def get_summary(self):
        if not os.path.exists(self.results_path):
            return []
        df = pd.read_csv(self.results_path)
        if df.empty:
            return []
            
        summary_df = df.groupby("model").agg({
            "mae": "mean",
            "rmse": "mean",
            "train_time_sec": "mean",
            "peak_memory_mb": "mean"
        }).reset_index()
        
        for col in ["mae", "rmse", "train_time_sec", "peak_memory_mb"]:
            summary_df[col] = summary_df[col].round(4)
            
        return summary_df.to_dict(orient="records")

    def trigger_quick_benchmark(self, quick: bool = True):
        script_path = os.path.abspath("benchmark/run_benchmark.py")
        custom_env = os.environ.copy()
        custom_env["BENCHMARK_MODE"] = "QUICK" if quick else "FULL"
        
        subprocess.Popen([sys.executable, script_path], env=custom_env)
        return {"status": "success", "message": "Background sub-pipeline started successfully."}