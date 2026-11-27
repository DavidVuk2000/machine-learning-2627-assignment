import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from Data_cleaning import split_data

TARGET = "body_style"
MODEL_TYPE = "random_forest"  # Keep in sync with categorization_v2.py
DATA_PATH = "data.csv"
OUTPUT_PREFIX = f"categorization_{MODEL_TYPE}"
MODEL_PATH = f"models/{OUTPUT_PREFIX}_best.joblib"
METRICS_PATH = f"results/{OUTPUT_PREFIX}_metrics.json"
PREDICTIONS_PATH = f"results/{OUTPUT_PREFIX}_test_predictions.csv"
TUNING_PATH = f"results/{OUTPUT_PREFIX}_tuning.csv"

os.makedirs("results", exist_ok=True)
best_model = joblib.load(MODEL_PATH)

if os.path.exists(METRICS_PATH) and os.path.exists(PREDICTIONS_PATH):
    with open(METRICS_PATH, encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)
    test_results = pd.read_csv(PREDICTIONS_PATH)
    y_true = test_results["y_true"]
    y_pred = test_results["y_pred"]
else:
    print("Saved predictions are missing; recreating them from the saved model (no fitting).")
    raw = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_true = split_data(raw, TARGET)
    y_pred = best_model.predict(X_test)

    model_params = best_model.named_steps["model"].get_params()
    if MODEL_TYPE == "random_forest":
        param_names = (
            "n_estimators",
            "max_depth",
            "min_samples_leaf",
            "max_features",
        )
    elif MODEL_TYPE == "hist_gradient_boosting":
        param_names = (
            "max_iter",
            "learning_rate",
            "max_leaf_nodes",
            "min_samples_leaf",
            "l2_regularization",
        )
    else:
        raise ValueError(
            "MODEL_TYPE must be 'random_forest' or 'hist_gradient_boosting'."
        )
    best_params = {
        name: model_params[name]
        for name in param_names
    }
    best_cv_macro_f1 = None
    if os.path.exists(TUNING_PATH):
        tuning_results = pd.read_csv(TUNING_PATH)
        best_cv_macro_f1 = float(tuning_results["mean_test_score"].max())

    metrics = {
        "best_params": best_params,
        "best_cv_macro_f1": best_cv_macro_f1,
        "train_accuracy": float(accuracy_score(y_train, best_model.predict(X_train))),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }
    pd.DataFrame({
        "y_true": y_true.to_numpy(),
        "y_pred": y_pred,
    }).to_csv(PREDICTIONS_PATH, index=False)
    with open(METRICS_PATH, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

print("Best parameters:", metrics["best_params"])
best_cv_score = metrics["best_cv_macro_f1"]
print("Best CV macro F1:", best_cv_score if best_cv_score is not None else "not available")
print("Train accuracy:", metrics["train_accuracy"])
print("Test accuracy:", metrics["test_accuracy"])
print("Test macro F1:", metrics["test_macro_f1"])
print("\nPer-class test results:")
print(classification_report(
    y_true,
    y_pred,
    labels=best_model.classes_,
    target_names=[str(label) for label in best_model.classes_],
    zero_division=0,
))

plot_confusion_matrix = False
if plot_confusion_matrix:
    cm = confusion_matrix(y_true, y_pred, labels=best_model.classes_)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=best_model.classes_,
    )
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.tight_layout()
    plt.show()

show_feature_importance = False
if show_feature_importance:
    classifier = best_model.named_steps["model"]
    if hasattr(classifier, "feature_importances_"):
        feature_names = best_model.named_steps["prep"].get_feature_names_out()
        importance = pd.Series(
            classifier.feature_importances_,
            index=feature_names,
        ).sort_values().tail(20)

        importance.plot(kind="barh", figsize=(10, 8))
        plt.xlabel("Feature importance")
        plt.title(f"{MODEL_TYPE.replace('_', ' ').title()} feature importance (top 20)")
        plt.tight_layout()
        os.makedirs("temp_figures", exist_ok=True)
        plt.savefig(
            f"temp_figures/{OUTPUT_PREFIX}_feature_importance.png",
            dpi=300,
        )
        plt.show()
    else:
        print(f"{MODEL_TYPE} does not expose feature_importances_.")

classifier = best_model.named_steps["model"]
if hasattr(classifier, "estimators_"):
    print("Number of trees:", len(classifier.estimators_))
elif hasattr(classifier, "n_iter_"):
    print("Boosting iterations:", classifier.n_iter_)
print("Classes:", best_model.classes_)
