import pandas as pd
from src.features import add_price_features

def test_returns():
    df = pd.DataFrame({"Close": [100, 101, 102]})
    df = add_price_features(df)

    assert "log_return" in df.columns