"""
Day 3 — Model Evaluation, Selection & Anomaly Diagnosis
Project: MetroCycle Operations Planning — Demand Forecasting Internship
Author: Aditya Mestry

Reads  : Forecasts/baseline_forecasts.csv
Writes : Forecasts/model_evaluation.csv
         Forecasts/top_3_errors.csv
         Evidence/chart_data_test_actual_vs_pred.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------------------------------------------------
# 0. Paths
# ------------------------------------------------------------------
FORECAST_DIR = Path("Forecasts")
EVIDENCE_DIR = Path("Evidence")

# ------------------------------------------------------------------
# 1. Metric Definitions
# ------------------------------------------------------------------
def calculate_metrics(y_true, y_pred):
    """Calculates MAE, RMSE, and WAPE."""
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    wape = (np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)) * 100
    return {"MAE": mae, "RMSE": rmse, "WAPE (%)": wape}

# ------------------------------------------------------------------
# 2. Main
# ------------------------------------------------------------------
def main():
    print("=" * 72)
    print("DAY 3 — MODEL EVALUATION & HOLDOUT TESTING")
    print("=" * 72)

    # Load data
    df = pd.read_csv(FORECAST_DIR / "baseline_forecasts.csv")
    df["dteday"] = pd.to_datetime(df["dteday"])

    # Re-create the splits (using row indexes)
    N = len(df)
    n_train = int(round(N * 0.70))
    n_val   = int(round(N * 0.15))
    
    val_df  = df.iloc[n_train : n_train + n_val].copy()
    test_df = df.iloc[n_train + n_val :].copy()

    # --------------------------------------------------------------
    # A. Validation Set Evaluation (Pick the winner)
    # --------------------------------------------------------------
    print("\n[1/3] Evaluating on Validation Set (109 days)...")
    
    naive_metrics = calculate_metrics(val_df["cnt"], val_df["forecast_naive"])
    ma7_metrics   = calculate_metrics(val_df["cnt"], val_df["forecast_ma7"])

    results_df = pd.DataFrame({
        "Model": ["Seasonal-Naive (t-7)", "Moving Average (MA7)"],
        "MAE": [naive_metrics["MAE"], ma7_metrics["MAE"]],
        "RMSE": [naive_metrics["RMSE"], ma7_metrics["RMSE"]],
        "WAPE (%)": [naive_metrics["WAPE (%)"], ma7_metrics["WAPE (%)"]]
    })
    
    # Round for display
    print(results_df.round(2).to_string(index=False))
    results_df.to_csv(FORECAST_DIR / "model_evaluation.csv", index=False)

    # Select winner based on lowest WAPE
    winner_col = "forecast_naive" if naive_metrics["WAPE (%)"] < ma7_metrics["WAPE (%)"] else "forecast_ma7"
    winner_name = "Seasonal-Naive (t-7)" if winner_col == "forecast_naive" else "Moving Average (MA7)"
    print(f"\n🏆 Winning Model: {winner_name}")

    # --------------------------------------------------------------
    # B. Final Holdout Test Evaluation (The ultimate exam)
    # --------------------------------------------------------------
    print(f"\n[2/3] Evaluating Winner on Holdout Test Set (110 days)...")
    test_metrics = calculate_metrics(test_df["cnt"], test_df[winner_col])
    
    print(f"  Holdout MAE  : {test_metrics['MAE']:.2f} bikes")
    print(f"  Holdout RMSE : {test_metrics['RMSE']:.2f} bikes")
    print(f"  Holdout WAPE : {test_metrics['WAPE (%)']:.2f} %")

    # --------------------------------------------------------------
    # C. Anomaly Diagnosis (Top 3 Errors)
    # --------------------------------------------------------------
    print("\n[3/3] Finding Top 3 Largest Prediction Errors on Test Set...")
    test_df["error"] = np.abs(test_df["cnt"] - test_df[winner_col])
    
    # Sort by largest error and get top 3
    top_errors = test_df.sort_values("error", ascending=False).head(3)
    
    # Add column for actual vs predicted difference
    top_errors_display = top_errors[["dteday", "cnt", winner_col, "error"]].copy()
    top_errors_display.columns = ["Date", "Actual", "Predicted", "Absolute Error"]
    top_errors_display["Date"] = top_errors_display["Date"].dt.date
    
    print(top_errors_display.round(1).to_string(index=False))
    top_errors_display.to_csv(FORECAST_DIR / "top_3_errors.csv", index=False)

    # --------------------------------------------------------------
    # D. Export Data for Charting (Day 6)
    # --------------------------------------------------------------
    # Save test actuals vs predictions for Chart 1
    chart_data = test_df[["dteday", "cnt", winner_col]].copy()
    chart_data.columns = ["Date", "Actual", "Forecast"]
    chart_data.to_csv(EVIDENCE_DIR / "chart_data_test_actual_vs_pred.csv", index=False)
    
    # Save validation metrics for Chart 2
    results_df.to_csv(EVIDENCE_DIR / "chart_data_validation_metrics.csv", index=False)

    print("\n✅ Evaluation metrics saved → Forecasts/model_evaluation.csv")
    print("✅ Top 3 errors saved      → Forecasts/top_3_errors.csv")
    print("✅ Chart data exported     → Evidence/ (2 files)")
    print("\n🎉 Day 3 Complete. Ready for 14-Day Future Projections on Day 4.")

if __name__ == "__main__":
    main()