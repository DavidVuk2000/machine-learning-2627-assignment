import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    recall_score,
)

from Data_cleaning import split_data

def show_results(
    output_prefixes,
    target="body_style",
    plot_confusion_matrix=False,
    show_feature_importance=False,
):
    if not output_prefixes:
        raise ValueError("Provide at least one result name.")

    if len(output_prefixes) > 1:
        metrics_by_prefix = {}
        for prefix in output_prefixes:
            metrics_path = f"results/{prefix}_metrics.json"
            if not os.path.exists(metrics_path):
                raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
            with open(metrics_path, encoding="utf-8") as metrics_file:
                metrics_by_prefix[prefix] = json.load(metrics_file)

        if any(
            metrics.get("best_cv_macro_f1") is None
            for metrics in metrics_by_prefix.values()
        ):
            raise ValueError("Each result must have a CV macro F1 score to compare.")
        output_prefix = max(
            metrics_by_prefix,
            key=lambda prefix: metrics_by_prefix[prefix]["best_cv_macro_f1"],
        )
        metrics = metrics_by_prefix[output_prefix]
    else:
        output_prefix = output_prefixes[0]
        metrics_path = f"results/{output_prefix}_metrics.json"
        with open(metrics_path, encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)

    model_path = f"models/{output_prefix}_best.joblib"
    predictions_path = f"results/{output_prefix}_test_predictions.csv"
    missing_files = [
        path
        for path in (model_path, predictions_path)
        if not os.path.exists(path)
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Required saved results file(s) not found: {', '.join(missing_files)}"
        )

    best_model = joblib.load(model_path)
    classifier = best_model.named_steps["model"]
    test_results = pd.read_csv(predictions_path)
    y_true = test_results["y_true"]
    y_pred = test_results["y_pred"]
    raw_data = pd.read_csv("data.csv")
    X_train, X_test, y_train, y_test = split_data(raw_data, target)
    train_pred = best_model.predict(X_train)
    train_macro_recall = recall_score(
        y_train,
        train_pred,
        labels=best_model.classes_,
        average="macro",
        zero_division=0,
    )
    test_macro_recall = recall_score(
        y_true,
        y_pred,
        labels=best_model.classes_,
        average="macro",
        zero_division=0,
    )

    print("======================================================================")
    print(f"Loaded {classifier.__class__.__name__} model and results from {output_prefix}.")
    print("======================================================================")
    print("\nBest parameters:", metrics["best_params"])
    best_cv_score = metrics["best_cv_macro_f1"]
    best_cv_score_display = (
        f"{best_cv_score:.3f}" if best_cv_score is not None else "not available"
    )
    print("Best CV macro F1:", best_cv_score_display)
    print(f"Train accuracy: {metrics['train_accuracy']:.3f}")
    print(f"Train macro recall: {train_macro_recall:.3f}")
    print(f"Test accuracy: {metrics['test_accuracy']:.3f}")
    print(f"Test macro F1: {metrics['test_macro_f1']:.3f}")
    print(f"Test macro recall: {test_macro_recall:.3f}")
    print("\nPer-class test results:")
    print(classification_report(
        y_true,
        y_pred,
        labels=best_model.classes_,
        target_names=[str(label) for label in best_model.classes_],
        digits=3,
        zero_division=0,
    ))

    if plot_confusion_matrix:
        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=best_model.classes_,
            normalize="true",
        )
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=best_model.classes_,
        )
        fig, ax = plt.subplots(figsize=(10, 10))
        disp.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            xticks_rotation=45,
            values_format=".2f",
        )
        ax.tick_params(axis="both", labelsize=13)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
        if disp.text_ is not None:
            for annotation in disp.text_.ravel():
                annotation.set_fontsize(12)
        parameter_short_names = {
            "n_estimators": "trees",
            "max_depth": "depth",
            "max_features": "feat",
            "min_samples_leaf": "min",
            "max_iter": "it",
            "learning_rate": "lr",
            "max_leaf_nodes": "nodes",
            "l2_regularization": "l2",
        }
        best_params = ", ".join(
            f"{parameter_short_names.get(name.removeprefix('model__'), name)}={value}"
            for name, value in metrics["best_params"].items()
        )
        model_name = {
            "RandomForestClassifier": "Random Forest",
            "HistGradientBoostingClassifier": "Hist Gradient Boosting",
        }.get(classifier.__class__.__name__, classifier.__class__.__name__)
        ax.set_title(
            f"{model_name} confusion matrix\nBest params: {best_params}",
            fontsize=16,
        )
        fig.tight_layout()
        os.makedirs("temp_figures", exist_ok=True)
        confusion_matrix_path = (
            f"temp_figures/{output_prefix}_confusion_matrix.png"
        )
        fig.savefig(confusion_matrix_path, dpi=300, bbox_inches="tight")
        print(f"Saved confusion matrix to {confusion_matrix_path}")
        plt.show()

    if show_feature_importance:
        print(
            f"Calculating test-set permutation importance for "
            f"{classifier.__class__.__name__}."
        )
        permutation = permutation_importance(
            best_model,
            X_test,
            y_test,
            scoring="f1_macro",
            n_repeats=5,
            random_state=42,
            n_jobs=-1,
        )
        importance = pd.Series(
            permutation.importances_mean,
            index=X_test.columns,
        ).sort_values().tail(20)

        importance.plot(kind="barh", figsize=(10, 8))
        plt.xlabel("Decrease in test macro-F1 after permutation")
        plt.title(
            f"{classifier.__class__.__name__} permutation importance (top 20)"
        )
        plt.tight_layout()
        os.makedirs("temp_figures", exist_ok=True)
        plt.savefig(
            f"temp_figures/{output_prefix}_feature_importance.png",
            dpi=300,
        )
        plt.show()



if __name__ == "__main__":
    show_results(
        ["categorization_random_forest_20261130_104631_4hyperparams_192tested"],
        target="body_style",
        plot_confusion_matrix=True,
        show_feature_importance=True,
    )
    show_results(
        ["categorization_hist_gradient_boosting_20261130_195921_5hyperparams_81tested",
         "categorization_hist_gradient_boosting_20261130_220655_5hyperparams_81tested",
         "categorization_hist_gradient_boosting_20261201_014120_5hyperparams_81tested"],
        target="body_style",
        plot_confusion_matrix=True,
        show_feature_importance=True,
    )


# categorization_random_forest_20261130_104631_4hyperparams_192tested

# categorization_hist_gradient_boosting_20261130_195921_5hyperparams_81tested
# categorization_hist_gradient_boosting_20261130_220655_5hyperparams_81tested
# categorization_hist_gradient_boosting_20261201_014120_5hyperparams_81tested