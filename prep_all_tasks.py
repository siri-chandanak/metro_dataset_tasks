import argparse
import os
import numpy as np
import pandas as pd
from pathlib import Path

# Failure window
FAILURE_WINDOWS = [
    ("2020-04-18 00:00:00", "2020-04-18 23:59:00"),
    ("2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("2020-07-15 14:30:00", "2020-07-15 19:00:00"),
]

# Column names as they appear in the raw CSV
SENSOR_COLS = [
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
    "Oil_temperature", "Motor_current", "COMP", "DV_eletric",
    "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses",
]

def load_raw(path: str):
    print(f"Loading {path} ...")
    df = pd.read_csv(path)
    # Reads the file and normalises column names — removes leading/trailing spaces and 
    # replaces spaces with underscores. 
    # This handles the Unnamed:_0 index column from the raw file without crashing.
    df.columns = df.columns.str.strip().str.replace(" ", "_")
    # Finds whichever column contains "timestamp", parses it as a proper datetime object,and 
    # sorts chronologically. Sorting is important — all 3 tasks depend on time-based splits 
    # working correctly.
    ts_col = [c for c in df.columns if "timestamp" in c.lower() or "time" in c.lower()]
    if ts_col:
        df["timestamp"] = pd.to_datetime(df[ts_col[0]])
    else:
        raise ValueError("No timestamp column found. Check column names: " + str(df.columns.tolist()))
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"  Loaded {len(df):,} rows from {df['timestamp'].min()} to {df['timestamp'].max()}")
    return df


# Checks for duplicate timestamps. In 1Hz industrial logging, clock resets or buffer overflows 
# can occasionally produce two rows with the same second. 
# 0 duplicates
def clean_data(df):
    print("---- Data Cleaning ----")
    original_len = len(df)
    # Remove duplicate timestamps
    dupes = df.duplicated(subset=["timestamp"]).sum()
    if dupes > 0:
        df = df.drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        print(f"  Removed {dupes:,} duplicate timestamps")
    else:
        print("  Duplicate timestamps: 0")
    # Actual ranges for transparency
    analogue_cols = [c for c in ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
                                  "Motor_current", "Oil_temperature"] if c in df.columns]
    print("  Actual sensor value ranges:")
    print(f"  {'Column':<20} {'min':>9} {'p1':>9} {'median':>9} {'p99':>9} {'max':>9}")
    print("  " + "-" * 58)
    for col in analogue_cols:
        s = df[col]
        print(f"  {col:<20} {s.min():>9.3f} {s.quantile(0.01):>9.3f} "
              f"{s.median():>9.3f} {s.quantile(0.99):>9.3f} {s.max():>9.3f}")
    physical_bounds = {
        "TP2":             (-0.5,  12.0),
        "TP3":             ( 0.0,  12.0),
        "H1":              (-0.5,  12.0), 
        "DV_pressure":     (-0.5,  12.0),
        "Reservoirs":      ( 0.0,  12.0),
        "Motor_current":   (-0.5,  12.0), 
        "Oil_temperature": (10.0, 130.0),
    }
    print("  Applying physical bounds (only removes true sensor faults):")
    for col, (lo, hi) in physical_bounds.items():
        if col not in df.columns:
            continue
        mask = (df[col] < lo) | (df[col] > hi)
        n = mask.sum()
        if n > 0:
            df = df[~mask].reset_index(drop=True)
            print(f"  Removed {n:,} rows: {col} outside [{lo}, {hi}]")
        else:
            print(f"  {col}: all values within physical bounds [{lo}, {hi}] ✓")
    # Check digital signals are binary
    digital_cols = [c for c in ["COMP", "DV_eletric", "Towers", "MPG", "LPS",
                                  "Pressure_switch", "Oil_level", "Caudal_impulses"]
                    if c in df.columns]
    print("  Digital signal check:")
    for col in digital_cols:
        non_binary = [v for v in df[col].unique() if v not in (0, 1, 0.0, 1.0)]
        if non_binary:
            print(f"  WARNING: {col} has unexpected values: {non_binary[:5]}")
        else:
            print(f"  {col}: binary values only")

    # Ensure chronological order
    df = df.sort_values("timestamp").reset_index(drop=True)
    removed = original_len - len(df)
    print(f"  Total rows removed: {removed:,} ({removed/original_len*100:.3f}%)")
    print(f"  Clean dataset size:  {len(df):,} rows")
    return df


def make_dirs(*paths):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


# TASK 1 — Binary Failure Prediction
# ----------------------------------------------------

def build_task1(df: pd.DataFrame, out_dir: str):
    """
    Label: will_fail_next_6h (1 if a failure starts within the next 6 hours)
    Granularity: 10-minute aggregated windows (mean of sensor readings).
    Train: Feb–Apr 2020   Test: May–Aug 2020
    """
    print("\n-------- Task 1: Failure Prediction --------")
    make_dirs(out_dir)
    df2 = df.copy()
    df2 = df2.set_index("timestamp")
    agg_dict = {c: "mean" for c in SENSOR_COLS if c in df2.columns}
    agg = df2[list(agg_dict.keys())].resample("10min").mean().reset_index()
    agg = agg.dropna().reset_index(drop=True)
    failure_starts = pd.to_datetime([w[0] for w in FAILURE_WINDOWS])
    def label_fn(ts):
        horizon = ts + pd.Timedelta(hours=6)
        return int(any((ts <= fs <= horizon) for fs in failure_starts))
    agg["will_fail_next_6h"] = agg["timestamp"].apply(label_fn)
    print(f"  Windows: {len(agg):,}  |  Failures: {agg['will_fail_next_6h'].sum()}")
    # Time-based split: train = Feb–Apr, test = May–Aug
    split_date = pd.Timestamp("2020-05-01")
    train = agg[agg["timestamp"] < split_date].reset_index(drop=True)
    test  = agg[agg["timestamp"] >= split_date].reset_index(drop=True)
    train.insert(0, "id", range(len(train)))
    test.insert(0,  "id", range(len(train), len(train) + len(test)))
    feature_cols = ["id", "timestamp"] + [c for c in SENSOR_COLS if c in agg.columns]
    train_out = train[feature_cols + ["will_fail_next_6h"]]
    test_out  = test[feature_cols]
    solution = test[["id", "will_fail_next_6h"]]
    sample_sub = test[["id"]].copy()
    sample_sub["will_fail_next_6h"] = 0
    train_out.to_csv(f"{out_dir}/train.csv", index=False)
    test_out.to_csv(f"{out_dir}/test.csv", index=False)
    solution.to_csv(f"{out_dir}/solution.csv", index=False)
    sample_sub.to_csv(f"{out_dir}/sample_submission.csv", index=False)
    solution.rename(columns={"will_fail_next_6h": "will_fail_next_6h"}).to_csv(
        f"{out_dir}/perfect_submission.csv", index=False)
    print(f"  Train rows: {len(train_out):,}  |  Test rows: {len(test_out):,}")
    print(f"  Saved to {out_dir}/")

# TASK 2 — Compressor Operating State Classification
# -----------------------------------------------------

def build_task2(df: pd.DataFrame, out_dir: str):
    """
    Label: compressor_state  (0=off, 1=offloaded, 2=active)
    Granularity: every 10th row (~10s intervals).
    Train: Feb–Mar   Test: Apr–Aug
    """
    print("\n-------- Task 2: Compressor State Classification --------")
    make_dirs(out_dir)
    df2 = df.copy()
    mc = "Motor_current"
    if mc not in df2.columns:
        raise ValueError(f"Column '{mc}' not found.")
    conditions = [
        df2[mc] < 1.0,
        (df2[mc] >= 1.0) & (df2[mc] < 5.5),
        df2[mc] >= 5.5,
    ]
    df2["compressor_state"] = np.select(conditions, [0, 1, 2], default=0)
    df2 = df2.iloc[::10].reset_index(drop=True)
    print(f"  Rows after sampling: {len(df2):,}")
    print(f"  State distribution:\n{df2['compressor_state'].value_counts().sort_index()}")
    split_date = pd.Timestamp("2020-04-01")
    train = df2[df2["timestamp"] < split_date].reset_index(drop=True)
    test  = df2[df2["timestamp"] >= split_date].reset_index(drop=True)
    train.insert(0, "id", range(len(train)))
    test.insert(0,  "id", range(len(train), len(train) + len(test)))
    feature_cols = ["id", "timestamp"] + [c for c in SENSOR_COLS if c in df2.columns and c != "Motor_current"]
    train_out = train[feature_cols + ["compressor_state"]]
    test_out  = test[feature_cols]
    solution   = test[["id", "compressor_state"]]
    sample_sub = test[["id"]].copy()
    sample_sub["compressor_state"] = 0
    perfect_sub = solution.copy()
    train_out.to_csv(f"{out_dir}/train.csv", index=False)
    test_out.to_csv(f"{out_dir}/test.csv", index=False)
    solution.to_csv(f"{out_dir}/solution.csv", index=False)
    sample_sub.to_csv(f"{out_dir}/sample_submission.csv", index=False)
    perfect_sub.to_csv(f"{out_dir}/perfect_submission.csv", index=False)
    print(f"  Train rows: {len(train_out):,}  |  Test rows: {len(test_out):,}")
    print(f"  Saved to {out_dir}/")


# TASK 3 — Oil Temperature Regression
# -------------------------------------------------------

def build_task3(df: pd.DataFrame, out_dir: str):
    """
    Target: Oil_temperature (°C)
    Granularity: every 30th row (~0.5 min intervals) for file size.
    Train: Feb–Apr   Test: May–Aug
    """
    print("\n-------- Task 3: Oil Temperature Regression --------")
    make_dirs(out_dir)
    df2 = df.copy()
    df2 = df2.set_index("timestamp")
    for col in ["TP2", "TP3", "Reservoirs"]:
        if col in df2.columns:
            df2[f"{col}_roll5m"] = df2[col].rolling("5min").mean()
    df2 = df2.reset_index()
    df2 = df2.iloc[::30].reset_index(drop=True)
    df2 = df2.dropna().reset_index(drop=True)
    print(f"  Rows after sampling: {len(df2):,}")
    print(f"  Oil_temperature — mean: {df2['Oil_temperature'].mean():.2f}, std: {df2['Oil_temperature'].std():.2f}")
    split_date = pd.Timestamp("2020-05-01")
    train = df2[df2["timestamp"] < split_date].reset_index(drop=True)
    test  = df2[df2["timestamp"] >= split_date].reset_index(drop=True)
    train.insert(0, "id", range(len(train)))
    test.insert(0,  "id", range(len(train), len(train) + len(test)))
    extra_roll = [c for c in df2.columns if c.endswith("_roll5m")]
    feature_cols = ["id", "timestamp"] + [
        c for c in SENSOR_COLS if c in df2.columns and c != "Oil_temperature"] + extra_roll
    train_out = train[feature_cols + ["Oil_temperature"]]
    test_out  = test[feature_cols]
    solution   = test[["id", "Oil_temperature"]]
    sample_sub = test[["id"]].copy()
    sample_sub["Oil_temperature"] = df2["Oil_temperature"].mean().round(2)
    perfect_sub = solution.copy()
    train_out.to_csv(f"{out_dir}/train.csv", index=False)
    test_out.to_csv(f"{out_dir}/test.csv", index=False)
    solution.to_csv(f"{out_dir}/solution.csv", index=False)
    sample_sub.to_csv(f"{out_dir}/sample_submission.csv", index=False)
    perfect_sub.to_csv(f"{out_dir}/perfect_submission.csv", index=False)
    print(f"  Train rows: {len(train_out):,}  |  Test rows: {len(test_out):,}")
    print(f"  Saved to {out_dir}/")


# MAIN
# ----------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to MetroPT3(AirCompressor).csv")
    parser.add_argument("--out-dir", default=".", help="Root output directory")
    args = parser.parse_args()
    df_raw = load_raw(args.input)
    df_raw = clean_data(df_raw)
    base = args.out_dir
    build_task1(df_raw, f"{base}/task1_failure_prediction")
    build_task2(df_raw, f"{base}/task2_compressor_state")
    build_task3(df_raw, f"{base}/task3_oil_temperature")
    print("\nAll tasks prepared successfully!")