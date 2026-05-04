import yfinance as yf
import pandas as pd
import os
from fredapi import Fred
from src.utils import ensure_dir, load_tickers

RAW_PRICE_DIR = "data/raw/prices/"
RAW_FRED_DIR = "data/raw/fred/"

def download_prices():
    ensure_dir(RAW_PRICE_DIR)
    tickers = load_tickers()

    for t in tickers:
        path = f"{RAW_PRICE_DIR}/{t}.csv"
        if not os.path.exists(path):
            df = yf.download(t, start="2010-01-01")
            df.to_csv(path)

def download_fred():
    ensure_dir(RAW_FRED_DIR)

    api_key = os.getenv("FRED_API_KEY")
    if api_key is None:
        raise ValueError("FRED_API_KEY not set in environment variables.")

    fred = Fred(api_key=api_key)

    series = ["UNRATE", "CPIAUCSL", "FEDFUNDS"]

    for s in series:
        path = f"{RAW_FRED_DIR}/{s}.csv"
        if not os.path.exists(path):
            data = fred.get_series(s)
            data.to_csv(path)