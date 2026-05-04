from src.utils import set_seed
from src.data_download import download_prices
from src.dataset import build_dataset
from src.models import get_models
from src.evaluation import walk_forward_split, evaluate_model
from src.data_download import download_prices, download_fred

import pandas as pd

def main():
    set_seed()

    print("Downloading data...")
    download_prices()
    download_fred

    print("Building dataset...")
    df = build_dataset()

    features = [col for col in df.columns if col not in ["Date", "Ticker", "target"]]

    models = get_models()

    for name, model in models.items():
        print(f"\nModel: {name}")
        results = []

        for i, (train, test) in enumerate(walk_forward_split(df)):
            metrics = evaluate_model(model, train, test, features)
            print(f"Fold {i}: {metrics}")
            results.append(metrics)

        print("Average:", pd.DataFrame(results).mean())

if __name__ == "__main__":
    main()