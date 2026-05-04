from utils import set_seed
from data_download import download_prices
from dataset import build_dataset
from models import get_models
from evaluation import walk_forward_split, evaluate_model
from data_download import download_prices, download_fred
from plots import plot_fold_accuracy, plot_roc_curve, plot_feature_importance
import os
from models import get_models
import pandas as pd

def main():
    set_seed()

    print("Downloading data...")
    download_prices()
    download_fred()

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
        
    results = {}
    last_model = None
    last_test = None

    for name, model in models.items():
        print(f"\nModel: {name}")
        results[name] = []

        for i, (train, test) in enumerate(walk_forward_split(df)):
            metrics = evaluate_model(model, train, test, features)

            print(f"Fold {i}: {metrics}")
            results[name].append(metrics)

            # Save last model + test set for plots
            model.fit(train[features], train["target"])
            last_model = model
            last_test = test

        print("Average:", pd.DataFrame(results[name]).mean())
    
    #Plots
    os.makedirs("reports/figures", exist_ok=True)

    # Accuracy plot
    plot_fold_accuracy(results)

    # ROC + feature importance (use last model)
    X_test = last_test[features]
    y_test = last_test["target"]

    plot_roc_curve(last_model, X_test, y_test)
    plot_feature_importance(last_model, X_test.columns)


if __name__ == "__main__":
    main()
    