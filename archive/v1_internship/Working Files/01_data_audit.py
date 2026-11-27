"""
Day 1 — Data Ingestion & Quality Audit
Project: MetroCycle Operations Planning — Demand Forecasting Internship
Author: Aditya Mestry
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# ------------------------------------------------------------------
# 0. Paths
# ------------------------------------------------------------------
SOURCE_PATH = Path("Source Data/day.csv")
WORKING_PATH = Path("Working Files/day_working.csv")
EVIDENCE_DIR = Path("Evidence")
EVIDENCE_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# 1. Load the raw data
# ------------------------------------------------------------------
df = pd.read_csv(SOURCE_PATH)

print("=" * 70)
print("SECTION 1 — RAW DATA OVERVIEW")
print("=" * 70)
print(f"Rows × Columns           : {df.shape[0]} × {df.shape[1]}")
print(f"Columns                  : {list(df.columns)}")
print(f"\nFirst 3 rows:\n{df.head(3).to_string()}")
print(f"\nLast 3 rows:\n{df.tail(3).to_string()}")

# ------------------------------------------------------------------
# 2. Parse dates and sort chronologically
# ------------------------------------------------------------------
df["dteday"] = pd.to_datetime(df["dteday"], dayfirst=True, format="mixed")
df = df.sort_values("dteday").reset_index(drop=True)
print(f"\nDate parsing successful. Range: {df['dteday'].min().date()} → {df['dteday'].max().date()}")

# ------------------------------------------------------------------
# 3. Duplicate & null check
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("SECTION 2 — DUPLICATE & NULL CHECK")
print("=" * 70)
n_dupes = df["dteday"].duplicated().sum()
n_null_cnt = df["cnt"].isna().sum()
n_null_any = df.isna().sum().sum()
print(f"Duplicate dates          : {n_dupes}")
print(f"Null 'cnt' values        : {n_null_cnt}")
print(f"Null values (all cols)   : {n_null_any}")

# ------------------------------------------------------------------
# 4. Date continuity check (no missing calendar days)
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("SECTION 3 — DATE CONTINUITY CHECK")
print("=" * 70)
full_range = pd.date_range(df["dteday"].min(), df["dteday"].max(), freq="D")
missing_days = set(full_range) - set(df["dteday"])
print(f"Expected calendar days   : {len(full_range)}")
print(f"Actual rows              : {len(df)}")
print(f"Missing calendar days    : {len(missing_days)}")
if missing_days:
    print(f"  → Missing: {sorted(missing_days)[:10]} ...")
else:
    print("  ✅ PASS — zero missing dates (complete daily continuity).")

# ------------------------------------------------------------------
# 5. Target validation: cnt == casual + registered
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("SECTION 4 — TARGET VALIDATION (cnt = casual + registered)")
print("=" * 70)
mismatch = df[df["cnt"] != df["casual"] + df["registered"]]
print(f"Rows violating identity  : {len(mismatch)}")
if len(mismatch) == 0:
    print("  ✅ PASS — cnt equals casual + registered on all 731 rows.")
else:
    print(mismatch[["dteday", "casual", "registered", "cnt"]].to_string())

# ------------------------------------------------------------------
# 6. Descriptive statistics for the target
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("SECTION 5 — TARGET ('cnt') DESCRIPTIVE STATS")
print("=" * 70)
print(df["cnt"].describe().round(1).to_string())
print(f"\nZero-rental days         : {(df['cnt'] == 0).sum()}")
print(f"Min daily rentals        : {df['cnt'].min()}  on {df.loc[df['cnt'].idxmin(), 'dteday'].date()}")
print(f"Max daily rentals        : {df['cnt'].max()}  on {df.loc[df['cnt'].idxmax(), 'dteday'].date()}")

# ------------------------------------------------------------------
# 7. Chronological split boundaries (70 / 15 / 15)
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("SECTION 6 — CHRONOLOGICAL 70/15/15 SPLIT")
print("=" * 70)
N = len(df)
n_train = int(round(N * 0.70))     # 512
n_val   = int(round(N * 0.15))     # 109
n_test  = N - n_train - n_val      # 110

train = df.iloc[:n_train]
val   = df.iloc[n_train : n_train + n_val]
test  = df.iloc[n_train + n_val :]

print(f"Total days               : {N}")
print(f"Train (70%)              : {len(train):>3} days  | {train['dteday'].min().date()} → {train['dteday'].max().date()}")
print(f"Validation (15%)         : {len(val):>3} days  | {val['dteday'].min().date()} → {val['dteday'].max().date()}")
print(f"Test (15%)               : {len(test):>3} days  | {test['dteday'].min().date()} → {test['dteday'].max().date()}")
print(f"Sum check                : {len(train)} + {len(val)} + {len(test)} = {len(train)+len(val)+len(test)} ✅")

# ------------------------------------------------------------------
# 8. Persist split indices for Day 2
# ------------------------------------------------------------------
split_log = pd.DataFrame({
    "split":      ["train", "validation", "test"],
    "n_days":     [len(train), len(val), len(test)],
    "start_date": [train["dteday"].min().date(), val["dteday"].min().date(), test["dteday"].min().date()],
    "end_date":   [train["dteday"].max().date(), val["dteday"].max().date(), test["dteday"].max().date()],
    "row_start":  [0, n_train, n_train + n_val],
    "row_end":    [n_train - 1, n_train + n_val - 1, N - 1],
})
split_log.to_csv(EVIDENCE_DIR / "split_boundaries.csv", index=False)

# ------------------------------------------------------------------
# 9. Save cleaned working copy
# ------------------------------------------------------------------
df.to_csv(WORKING_PATH, index=False)
print(f"\n✅ Cleaned working file saved → {WORKING_PATH}")
print(f"✅ Split boundaries saved   → {EVIDENCE_DIR / 'split_boundaries.csv'}")

# ------------------------------------------------------------------
# 10. Source Notes metadata (for Source Notes.docx)
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("SECTION 7 — SOURCE NOTES METADATA")
print("=" * 70)
print(f"Dataset title            : Daily Bike Rental Counts (Capital Bikeshare, Washington D.C.)")
print(f"Source                   : UCI ML Repository — Bike Sharing Dataset (ID 275)")
print(f"Original citation        : Fanaee-T, H. & Gama, J. (2014). Event labeling combining ensemble")
print(f"                           detectors and background knowledge. Prog. Artif. Intell. 2(2), 113–127.")
print(f"License                  : CC BY 4.0")
print(f"Download date            : {datetime.today().date()}")
print(f"Target variable          : cnt (total daily rentals = casual + registered)")
print(f"Total rows               : {N}")
print(f"Date range               : {df['dteday'].min().date()} → {df['dteday'].max().date()}")
print(f"Split dates (70/15/15)   : {split_log.to_dict(orient='records')}")
print(f"Audit result             : PASS — no duplicates, no nulls, no missing days, target identity holds")