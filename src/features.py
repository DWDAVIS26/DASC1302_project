import pandas as pd
import numpy as np

def add_price_features(df):
    df = df.sort_values("Date")

    close = pd.to_numeric(df["Close"], errors="coerce")

    df["log_return"] = np.log(close / close.shift(1))

    df["ret_5"] = df["log_return"].rolling(5).mean()
    df["ret_20"] = df["log_return"].rolling(20).mean()

    df["vol_10"] = df["log_return"].rolling(10).std()
    df["vol_20"] = df["log_return"].rolling(20).std()

    return df

def add_volume_features(df):
    df = df.sort_values("Date")
    df["vol_change"] = np.log(df["Volume"] / df["Volume"].shift(1))
    return df

def add_target(df):
    df = df.sort_values("Date")
    df["target"] = (df["log_return"].shift(-1) > 0).astype(int)
    return df

def add_cross_sectional_rank(df_all):
    df_all = df_all.sort_values("Date")
    df_all["rank"] = df_all.groupby("Date")["log_return"].rank()
    return df_all

def add_macro_features(df, macro_df):
    macro_df = macro_df.resample("D").ffill()

    df = df.join(macro_df, how="left")

    for col in macro_df.columns:
        for lag in range(1, 6):
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    return df