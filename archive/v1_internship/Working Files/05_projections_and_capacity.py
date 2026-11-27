"""
Day 4 — 14-Day Future Projections & Capacity Scenarios
Project: MetroCycle Operations Planning — Demand Forecasting Internship
Author: Aditya Mestry

Reads  : Forecasts/baseline_forecasts.csv
Writes : Forecasts/14_day_capacity_plan.csv
         Evidence/chart_data_fan_chart.csv
"""

import pandas as pd
import numpy as np
import math
from pathlib import Path

# ------------------------------------------------------------------
# 0. Paths
# ------------------------------------------------------------------
FORECAST_DIR = Path("Forecasts")
EVIDENCE_DIR = Path("Evidence")

def main():
    print("=" * 72)
    print("DAY 4 — 14-DAY FUTURE PROJECTIONS & CAPACITY SCENARIOS")
    print("=" * 72)

    # Load full historical forecasts
    df = pd.read_csv(FORECAST_DIR / "baseline_forecasts.csv")
    df["dteday"] = pd.to_datetime(df["dteday"])
    
    # We use the MA7 model (the winner)
    historical = df["cnt"].values
    
    # --------------------------------------------------------------
    # 1. Generate 14-Day Future Forecast (Rolling MA7)
    # --------------------------------------------------------------
    # We start forecasting on 2013-01-01. 
    # We use the last 7 days of 2012 actuals to bootstrap the first forecast.
    last_7_days = list(historical[-7:])
    
    future_dates = pd.date_range(start="2013-01-01", periods=14, freq="D")
    base_forecast = []
    
    # For a true rolling MA7, we use past predictions if we run out of actuals
    for i in range(14):
        # Average of the 7 days prior
        next_pred = np.mean(last_7_days)
        base_forecast.append(next_pred)
        
        # Append prediction to the history so the next day can use it
        last_7_days.pop(0)
        last_7_days.append(next_pred)

    # --------------------------------------------------------------
    # 2. Create Scenarios
    # --------------------------------------------------------------
    plan = pd.DataFrame({
        "Date": future_dates,
        "Base_Demand": np.round(base_forecast).astype(int),
    })
    
    plan["Lower_Demand"]  = (plan["Base_Demand"] * 0.90).round().astype(int)
    plan["Higher_Demand"] = (plan["Base_Demand"] * 1.10).round().astype(int)

    # --------------------------------------------------------------
    # 3. Calculate Coverage Units (Ceiling function)
    # Rule: 1 unit per 250 rentals.
    # --------------------------------------------------------------
    # We use math.ceil to round UP (e.g., 751 rentals needs 4 units, not 3)
    plan["Base_Units"]   = plan["Base_Demand"].apply(lambda x: math.ceil(x / 250))
    plan["Lower_Units"]  = plan["Lower_Demand"].apply(lambda x: math.ceil(x / 250))
    plan["Higher_Units"] = plan["Higher_Demand"].apply(lambda x: math.ceil(x / 250))

    # --------------------------------------------------------------
    # 4. Sensitivity Check (200 vs 300 Rentals per Unit)
    # --------------------------------------------------------------
    plan["Units_at_200"] = plan["Base_Demand"].apply(lambda x: math.ceil(x / 200))
    plan["Units_at_300"] = plan["Base_Demand"].apply(lambda x: math.ceil(x / 300))

    # --------------------------------------------------------------
    # 5. Display & Save
    # --------------------------------------------------------------
    print("\n📊 14-DAY CAPACITY PLAN (Base = MA7 Forecast)\n")
    
    # Format dates for display
    plan["DateStr"] = plan["Date"].dt.strftime("%Y-%m-%d")
    display_cols = ["DateStr", "Base_Demand", "Lower_Demand", "Higher_Demand", 
                    "Base_Units", "Lower_Units", "Higher_Units"]
    
    print(plan[display_cols].to_string(index=False))
    
    # Summary statistics
    print("\n📈 Summary (Peak Coverage Needs):")
    print(f"  Base scenario peak units   : {plan['Base_Units'].max()}")
    print(f"  Higher scenario peak units : {plan['Higher_Units'].max()}")
    print(f"  Sensitivity (Peak units if 200 rule) : {plan['Units_at_200'].max()}")
    print(f"  Sensitivity (Peak units if 300 rule) : {plan['Units_at_300'].max()}")

    # Save
    plan.drop(columns=["DateStr"]).to_csv(FORECAST_DIR / "14_day_capacity_plan.csv", index=False)
    plan.to_csv(EVIDENCE_DIR / "chart_data_fan_chart.csv", index=False)
    
    print(f"\n✅ 14-day plan saved → {FORECAST_DIR / '14_day_capacity_plan.csv'}")
    print(f"✅ Fan chart data saved → {EVIDENCE_DIR / 'chart_data_fan_chart.csv'}")
    print("\n🎉 Day 4 Complete. Ready for Operational Strategy & Report Writing on Day 5.")

if __name__ == "__main__":
    main()