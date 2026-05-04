import pandas as pd
from glob import glob
from src.features import *


files = glob("data/raw/prices/*.csv")

if len(files) == 0:
    raise ValueError("No price CSV files found. Did yfinance download run correctly?")


def build_dataset():
    files = glob("data/raw/prices/*.csv")

    dfs = []

    for f in files:
        ticker = f.split("\\")[-1].replace(".csv", "")

        df = pd.read_csv(f)
        
        df.index.name = "Date"
        df = df.reset_index()
        
        df["Ticker"] = ticker  # ALWAYS enforce
        
        df = df[df.iloc[:, 0] != "Ticker"]
        
        df.columns = [c.strip() for c in df.columns]
        
        

        # IMPORTANT: ensure datetime column exists properly
        df.rename(columns={df.columns[0]: "Date"}, inplace=True)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])

        

        dfs.append(df)
        df = df.dropna(subset=["Close"])
        
        df_all = pd.concat(dfs, ignore_index=True)
        df_all.columns = df_all.columns.str.strip()
        
        print(df_all.columns)
        print(df_all.head())
        
        assert "Ticker" in df_all.columns, "Ticker column missing after concatenation. Check CSV files."
        
        df_all = df_all.sort_values(["Ticker", "Date"])
        df_all.reset_index(inplace=True)
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]

    for col in numeric_cols:
        df_all[col] = pd.to_numeric(df_all[col], errors="coerce")

    if len(dfs) == 0:
        raise ValueError("No data loaded into dfs. Check raw CSV files.")
            
    # Ensure the column is named "Date"
    if "Date" not in df_all.columns:
        df_all.rename(columns={df_all.columns[0]: "Date"}, inplace=True)

    df_all = df_all.sort_values(["Ticker", "Date"])

    print(df_all.columns)
    print(df_all.head())

    if "Ticker" not in df_all.columns:
        raise ValueError("Ticker column missing — check data loading step")

    df_all = df_all.groupby("Ticker", group_keys=False).apply(add_price_features)
    df_all = df_all.sort_values(["Ticker", "Date"])

    df_all = df_all.groupby("Ticker", group_keys=False).apply(
        lambda x: add_volume_features(x)
    )
    df_all = df_all.groupby("Ticker", group_keys=False).apply(add_target)

    df_all = add_cross_sectional_rank(df_all)

    df_all.dropna(inplace=True)

    df_all.to_csv("data/processed/dataset.csv", index=False)

    return df_all