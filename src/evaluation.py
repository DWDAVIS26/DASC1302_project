import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

def walk_forward_split(df, n_splits=5):
    dates = sorted(df["Date"].unique())
    fold_size = len(dates) // n_splits

    for i in range(n_splits - 1):
        train_dates = dates[: (i+1)*fold_size]
        test_dates = dates[(i+1)*fold_size : (i+2)*fold_size]

        train = df[df["Date"].isin(train_dates)]
        test = df[df["Date"].isin(test_dates)]

        yield train, test

def evaluate_model(model, train, test, features):
    X_train = train[features]
    y_train = train["target"]

    X_test = test[features]
    y_test = test["target"]

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:,1]

    return {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, probs)
    }