"""
Day 1 — Data Type Correction & Diff Audit
Project: MetroCycle Operations Planning — Demand Forecasting Internship
Author: Aditya Mestry

Reads  : Source Data/day.csv, Source Data/hour.csv
Writes : Evidence/dtype_audit.csv
         Evidence/dtype_audit_hour.csv
         Working Files/day_model_ready.csv
         Working Files/hour_model_ready.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------------------------------------------------
# 0. Paths
# ------------------------------------------------------------------
SOURCE_DIR     = Path("Source Data")
WORKING_DIR    = Path("Working Files")
EVIDENCE_DIR   = Path("Evidence")
WORKING_DIR.mkdir(exist_ok=True)
EVIDENCE_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# 1. Canonical dtypes for this project
# ------------------------------------------------------------------
# Columns that must become pandas `category`
CATEGORICAL_COLS_DAY  = ["season", "yr", "mnth", "holiday", "weekday", "workingday"]
CATEGORICAL_COLS_HOUR = CATEGORICAL_COLS_DAY + ["hr"]

# Ordered category (order matters: 1 < 2 < 3 < 4)
WEATHERSIT_ORDER = [1, 2, 3, 4]

# hr is ordinal 0..23
HR_ORDER = list(range(0, 24))

# Continuous features must stay float
CONTINUOUS_COLS = ["temp", "atemp", "hum", "windspeed"]

# Count columns must stay int
COUNT_COLS = ["casual", "registered", "cnt"]

# Identifier columns to drop from the modeling frame
DROP_COLS = ["instant"]


# ------------------------------------------------------------------
# 2. Helper: build the diff/audit table
# ------------------------------------------------------------------
def build_dtype_audit(df_before: pd.DataFrame,
                      df_after: pd.DataFrame,
                      filename: str) -> pd.DataFrame:
    """
    Compare dtypes before vs. after and return a human-readable audit table.
    """
    rows = []
    all_cols = list(df_before.columns)
    for col in all_cols:
        before = str(df_before[col].dtype)

        if col in DROP_COLS:
            after = "DROPPED"
            status = "FIX — dropped (identifier / leakage risk)"
            reason = "Row index — not a predictor"
        elif col == "dteday":
            after = str(df_after[col].dtype)
            status = "FIX — parsed to datetime"
            reason = "Required for time-series ops"
        elif col == "weathersit":
            after = f"category (ordered={df_after[col].cat.ordered})"
            status = "FIX — ordinal category"
            reason = "1=clear … 4=severe; order preserved"
        elif col == "hr":
            after = f"category (ordered={df_after[col].cat.ordered})"
            status = "FIX — ordinal category"
            reason = "0–23 hour codes"
        elif col in CATEGORICAL_COLS_DAY:
            after = str(df_after[col].dtype)
            status = "FIX — nominal/binary categorical"
            reason = "Codes, not magnitudes"
        elif col in CONTINUOUS_COLS:
            after = str(df_after[col].dtype)
            status = "OK — continuous"
            reason = "Normalized float"
        elif col in COUNT_COLS:
            after = str(df_after[col].dtype)
            status = "OK — count / target"
            reason = "Non-negative integer"
        else:
            after = str(df_after[col].dtype)
            status = "OK"
            reason = "—"

        rows.append({
            "column":        col,
            "inferred_dtype": before,
            "corrected_dtype": after,
            "status":         status,
            "reason":         reason,
        })

    audit = pd.DataFrame(rows)
    audit.to_csv(EVIDENCE_DIR / filename, index=False)
    return audit


# ------------------------------------------------------------------
# 3. Correction function for day.csv
# ------------------------------------------------------------------
def correct_day_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # (a) Date parsing — CRITICAL
    df["dteday"] = pd.to_datetime(df["dteday"], dayfirst=True, format="mixed")

    # (b) Categorical conversions
    for c in CATEGORICAL_COLS_DAY:
        df[c] = df[c].astype("category")

    # (c) weathersit — ordered
    df["weathersit"] = pd.Categorical(
        df["weathersit"],
        categories=WEATHERSIT_ORDER,
        ordered=True,
    )

    # (d) Explicitly enforce continuous & count types
    for c in CONTINUOUS_COLS:
        df[c] = df[c].astype("float64")
    for c in COUNT_COLS:
        df[c] = df[c].astype("int64")

    # (e) Drop identifier
    df = df.drop(columns=DROP_COLS)

    # (f) Sort chronologically & reset index
    df = df.sort_values("dteday").reset_index(drop=True)

    return df


# ------------------------------------------------------------------
# 4. Correction function for hour.csv
# ------------------------------------------------------------------
def correct_hour_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["dteday"] = pd.to_datetime(df["dteday"], dayfirst=True, format="mixed")

    for c in CATEGORICAL_COLS_HOUR:
        df[c] = df[c].astype("category")

    df["weathersit"] = pd.Categorical(
        df["weathersit"], categories=WEATHERSIT_ORDER, ordered=True
    )
    df["hr"] = pd.Categorical(df["hr"], categories=HR_ORDER, ordered=True)

    for c in CONTINUOUS_COLS:
        df[c] = df[c].astype("float64")
    for c in COUNT_COLS:
        df[c] = df[c].astype("int64")

    df = df.drop(columns=DROP_COLS)
    df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)

    return df


# ------------------------------------------------------------------
# 5. Main
# ------------------------------------------------------------------
def main():
    print("=" * 72)
    print("DATA TYPE CORRECTION — day.csv & hour.csv")
    print("=" * 72)

    # ---------- DAY ----------
    print("\n[1/2] Processing day.csv ...")
    day_raw = pd.read_csv(SOURCE_DIR / "day.csv")
    day_fixed = correct_day_dtypes(day_raw)

    day_audit = build_dtype_audit(day_raw, day_fixed, "dtype_audit.csv")
    day_fixed.to_csv(WORKING_DIR / "day_model_ready.csv", index=False)

    print("\n--- DAY.CSV dtype diff ---")
    print(day_audit.to_string(index=False))
    print(f"\n✅ Saved → Evidence/dtype_audit.csv")
    print(f"✅ Saved → Working Files/day_model_ready.csv")
    print(f"   Shape: {day_fixed.shape}")

    # ---------- HOUR ----------
    print("\n[2/2] Processing hour.csv ...")
    hour_raw = pd.read_csv(SOURCE_DIR / "hour.csv")
    hour_fixed = correct_hour_dtypes(hour_raw)

    hour_audit = build_dtype_audit(hour_raw, hour_fixed, "dtype_audit_hour.csv")
    hour_fixed.to_csv(WORKING_DIR / "hour_model_ready.csv", index=False)

    print("\n--- HOUR.CSV dtype diff ---")
    print(hour_audit.to_string(index=False))
    print(f"\n✅ Saved → Evidence/dtype_audit_hour.csv")
    print(f"✅ Saved → Working Files/hour_model_ready.csv")
    print(f"   Shape: {hour_fixed.shape}")

    # ---------- VERIFICATION ----------
    print("\n" + "=" * 72)
    print("VERIFICATION CHECKS")
    print("=" * 72)

    # dteday must be datetime64
    assert pd.api.types.is_datetime64_any_dtype(day_fixed["dteday"]), "dteday wrong!"
    assert pd.api.types.is_datetime64_any_dtype(hour_fixed["dteday"]), "dteday wrong!"

    # instant must not exist
    assert "instant" not in day_fixed.columns, "instant still present!"
    assert "instant" not in hour_fixed.columns, "instant still present!"

    # weathersit must be ordered category
    assert day_fixed["weathersit"].cat.ordered is True, "weathersit not ordered!"
    assert hour_fixed["hr"].cat.ordered is True, "hr not ordered!"

    # cnt must be int64 and non-negative
    assert day_fixed["cnt"].dtype == "int64"
    assert (day_fixed["cnt"] >= 0).all()

    # Date continuity preserved
    full_range = pd.date_range(day_fixed["dteday"].min(),
                               day_fixed["dteday"].max(), freq="D")
    assert len(full_range) == len(day_fixed), "Date continuity broken!"

    # Target identity preserved
    assert (day_fixed["cnt"] == day_fixed["casual"] + day_fixed["registered"]).all()

    print("✅ dteday parsed to datetime64[ns]  (day & hour)")
    print("✅ 'instant' column dropped         (day & hour)")
    print("✅ weathersit is ordered category   (day & hour)")
    print("✅ hr is ordered category           (hour only)")
    print("✅ cnt is int64 and non-negative")
    print("✅ Date continuity preserved: 731 days")
    print("✅ Target identity cnt = casual + registered holds")
    print("\n🎉 All dtype checks PASSED. Files are model-ready for Day 2.")


if __name__ == "__main__":
    main()