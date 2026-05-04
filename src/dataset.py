import pandas as pd
from glob import glob
from features import *

REQUIRED_COLUMNS = {"Date", "Open", "High", "Low", "Close", "Volume"}

def validate_group(df, stage_name="unknown"):
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"[{stage_name}] Missing columns: {missing}")
    return df

def build_dataset():
    files = glob("data/raw/prices/*.csv")

    if len(files) == 0:
        raise ValueError("No price CSV files found. Did yfinance download run correctly?")

    dfs = []

    for f in files:
        ticker = f.split("\\")[-1].replace(".csv", "")

        df = pd.read_csv(f)

        # Clean column names
        df.columns = [c.strip() for c in df.columns]

        # Ensure Date column exists
        df.rename(columns={df.columns[0]: "Date"}, inplace=True)

        df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
        df = df.dropna(subset=["Date"])

        # Force ticker column
        df["Ticker"] = ticker

        # Drop bad rows if any
        df = df.dropna(subset=["Close"])

        dfs.append(df)

    # 🔥 CONCAT ONLY ONCE (IMPORTANT FIX)
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.columns = df_all.columns.str.strip()

    assert "Ticker" in df_all.columns, "Ticker missing after concat"
    assert "Date" in df_all.columns, "Date missing after concat"

    # Ensure numeric types
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in numeric_cols:
        df_all[col] = pd.to_numeric(df_all[col], errors="coerce")

    # Final safety checks
    assert "Ticker" in df_all.columns, "Ticker column missing after concat"

    df_all = df_all.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    print(df_all.columns.tolist())
    print("Ticker in columns?", "Ticker" in df_all.columns)
    

    # Feature engineering
    def safe_apply(group, func, name):
        ticker = group.name  # THIS is the key fix

        group = group.copy()
        group["Ticker"] = ticker  # restore column explicitly

        group = validate_group(group, f"{name} - BEFORE")
        out = func(group)

        if "Ticker" not in out.columns:
            out["Ticker"] = ticker

        out = validate_group(out, f"{name} - AFTER")
        return out
    df_all = df_all.groupby("Ticker", group_keys=False).apply(
    lambda g: safe_apply(g, add_price_features, "price_features")
)

    df_all = df_all.groupby("Ticker", group_keys=False).apply(
        lambda g: safe_apply(g, add_volume_features, "volume_features")
    )

    df_all = df_all.groupby("Ticker", group_keys=False).apply(
        lambda g: safe_apply(g, add_target, "target")
    )

    df_all = add_cross_sectional_rank(df_all)

    df_all.dropna(inplace=True)

    df_all.to_csv("data/processed/dataset.csv", index=False)

    return df_all