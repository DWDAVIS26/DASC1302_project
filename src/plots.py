import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import RocCurveDisplay


def plot_fold_accuracy(results):
    plt.figure()

    for model_name, folds in results.items():
        acc = [f["accuracy"] for f in folds]
        plt.plot(acc, label=model_name)

    plt.xlabel("Fold")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Across Walk-Forward Folds")
    plt.legend()

    plt.savefig("reports/figures/fold_accuracy.png")
    plt.show()


def plot_roc_curve(model, X_test, y_test):
    plt.figure()

    RocCurveDisplay.from_estimator(model, X_test, y_test)

    plt.title("ROC Curve")
    plt.savefig("reports/figures/roc_curve.png")
    plt.show()


def plot_feature_importance(model, feature_names):
    if not hasattr(model, "feature_importances_"):
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[-15:]

    plt.figure()
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), feature_names[indices])

    plt.title("Top Feature Importances (Random Forest)")
    plt.savefig("reports/figures/feature_importance.png")
    plt.show()