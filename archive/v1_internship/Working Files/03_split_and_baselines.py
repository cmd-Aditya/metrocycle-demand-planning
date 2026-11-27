"""
Day 2 — Chronological Splitting & Forecasting Baselines
Project: MetroCycle Operations Planning — Demand Forecasting Internship
Author: Aditya Mestry

Reads  : Working Files/day_model_ready.csv
Writes : Forecasts/baseline_forecasts.csv
         Evidence/split_summary.txt
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------------------------------------------------
# 0. Paths & Setup
# ------------------------------------------------------------------
WORKING_DIR   = Path("Working Files")
FORECAST_DIR  = Path("Forecasts")
EVIDENCE_DIR  = Path("Evidence")
FORECAST_DIR.mkdir(exist_ok=True)
EVIDENCE_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# 1. Load and Re-apply dtypes
# ------------------------------------------------------------------
def load_clean_day() -> pd.DataFrame:
    """Load CSV and re-apply category/datetime formatting lost during save."""
    df = pd.read_csv(WORKING_DIR / "day_model_ready.csv")
    
    # Re-parse date (handles the [us] format safely)
    df["dteday"] = pd.to_datetime(df["dteday"])
    
    # Re-apply categorical types
    cat_cols = ["season", "yr", "mnth", "holiday", "weekday", "workingday"]
    for c in cat_cols:
        df[c] = df[c].astype("category")
        
    df["weathersit"] = pd.Categorical(df["weathersit"], categories=[1,2,3,4], ordered=True)
    
    return df.sort_values("dteday").reset_index(drop=True)

# ------------------------------------------------------------------
# 2. Chronological Splits
# ------------------------------------------------------------------
def split_data(df: pd.DataFrame):
    N = len(df)
    n_train = int(round(N * 0.70))
    n_val   = int(round(N * 0.15))
    
    train = df.iloc[:n_train].copy()
    val   = df.iloc[n_train : n_train + n_val].copy()
    test  = df.iloc[n_train + n_val :].copy()
    
    return train, val, test

# ------------------------------------------------------------------
# 3. Forecast Generators (Leakage-Free)
# ------------------------------------------------------------------
def generate_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generates forecasts for the WHOLE series using only past data.
    - For first 7 days: fallback to overall train mean.
    - t-7 model: looks exactly 7 days back.
    - MA7 model: averages the previous 7 days.
    """
    y = df["cnt"].values
    
    # Calculate train mean for fallback (first 7 days)
    n_train = int(round(len(df) * 0.70))
    train_mean = df["cnt"].iloc[:n_train].mean()
    
    naive_forecast = []
    ma7_forecast = []
    
    for t in range(len(y)):
        if t < 7:
            # Not enough history yet — use train mean
            naive_forecast.append(train_mean)
            ma7_forecast.append(train_mean)
        else:
            # t-7: predict from exactly 7 days ago (same weekday)
            naive_forecast.append(y[t - 7])
            
            # MA7: average the previous 7 days
            ma7_forecast.append(np.mean(y[t-7:t]))
            
    df["forecast_naive"] = naive_forecast
    df["forecast_ma7"]   = ma7_forecast
    
    return df

# ------------------------------------------------------------------
# 4. Main
# ------------------------------------------------------------------
def main():
    print("=" * 72)
    print("DAY 2 — CHRONOLOGICAL SPLITS & BASELINE FORECASTS")
    print("=" * 72)
    
    # Load
    df = load_clean_day()
    print(f"Loaded {len(df)} rows from {df['dteday'].min().date()} to {df['dteday'].max().date()}")
    
    # Split
    train, val, test = split_data(df)
    
    summary = f"""
CHRONOLOGICAL SPLIT SUMMARY
---------------------------
Total Days  : {len(df)}
Train (70%) : {len(train):>3} days | {train['dteday'].min().date()} to {train['dteday'].max().date()}
Val   (15%) : {len(val):>3} days | {val['dteday'].min().date()} to {val['dteday'].max().date()}
Test  (15%) : {len(test):>3} days | {test['dteday'].min().date()} to {test['dteday'].max().date()}
"""
    print(summary)
    with open(EVIDENCE_DIR / "split_summary.txt", "w") as f:
        f.write(summary)
        
    # Generate Forecasts
    print("Generating leakage-free forecasts for the entire timeline...")
    df_forecasted = generate_forecasts(df)
    
    # Verify no leakage: Check a date in the validation set
    val_start_idx = len(train)
    sample_date = df_forecasted.iloc[val_start_idx]["dteday"].date()
    sample_actual = df_forecasted.iloc[val_start_idx]["cnt"]
    sample_naive = df_forecasted.iloc[val_start_idx]["forecast_naive"]
    prev_actual = df_forecasted.iloc[val_start_idx - 7]["cnt"]
    
    print(f"\nSpot check (Leakage test) on {sample_date}:")
    print(f"  Actual: {sample_actual}")
    print(f"  Naive Forecast: {sample_naive}")
    print(f"  Actual 7 days prior: {prev_actual}")
    assert sample_naive == prev_actual, "Leakage detected!"
    print("  ✅ Verified: Naive forecast exactly matches the value from 7 days prior.")
    
    # Save
    out_cols = ["dteday", "cnt", "forecast_naive", "forecast_ma7"]
    df_forecasted[out_cols].to_csv(FORECAST_DIR / "baseline_forecasts.csv", index=False)
    
    print(f"\n✅ Baseline forecasts saved → {FORECAST_DIR / 'baseline_forecasts.csv'}")
    print(f"   Columns: {out_cols}")
    print("\n🎉 Day 2 Complete. Ready for Model Evaluation on Day 3.")

if __name__ == "__main__":
    main()