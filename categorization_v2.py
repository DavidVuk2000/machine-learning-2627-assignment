# Data Processing
import os
import json
import joblib
import pandas as pd
from datetime import datetime

# Modelling
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

# From data_cleaning.py
from Data_cleaning import split_data, preprocessor

    # ======================================================================
    # Parameters to run the file.
    # ======================================================================

def run_categorization_v2(TARGET = "body_style", MODEL_TYPE="random_forest", RANDOM_STATE = 42, N_ITER = 3, CUSTOM_PARAMS=False, CUSTOM_PARAM_DISTRIBUTIONS = {
        "random_forest": {
            "model__n_estimators": [100, 200, 400],
            "model__max_depth": [10, 20, 30, None],
            "model__min_samples_leaf": [1, 2, 5, 10],
            "model__max_features": [0.3, 0.5, 0.8, "sqrt"],
        },
        "hist_gradient_boosting": {
            "model__max_iter": [100, 200, 300],
            "model__learning_rate": [0.03, 0.06, 0.1],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [20, 50, 100],
            "model__l2_regularization": [0.0, 1.0, 10.0],
        },
    }):
     # MODEL_TYPE = "random_forest" or "hist_gradient_boosting"

    

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    raw = pd.read_csv("data.csv")
    X_train, X_test, y_train, y_test = split_data(raw, TARGET)
    print("Train:", X_train.shape, "| Test:", X_test.shape)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    if MODEL_TYPE == "random_forest":
        classifier = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
        param_distributions = {
            "model__n_estimators": [100, 200, 400],
            "model__max_depth": [10, 20, 30, None],
            "model__min_samples_leaf": [1, 2, 5, 10],
            "model__max_features": [0.3, 0.5, 0.8, "sqrt"],
        }
    elif MODEL_TYPE == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
        param_distributions = {
            "model__max_iter": [100, 200, 300],
            "model__learning_rate": [0.03, 0.06, 0.1],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [20, 50, 100],
            "model__l2_regularization": [0.0, 1.0, 10.0],
        }
    else:
        raise ValueError(
            "MODEL_TYPE must be 'random_forest' or 'hist_gradient_boosting'."
        )

    if CUSTOM_PARAMS:
        param_distributions = CUSTOM_PARAM_DISTRIBUTIONS[MODEL_TYPE]
        if not param_distributions or any(
            not values for values in param_distributions.values()
        ):
            raise ValueError("Custom parameter selections must not be empty.")
        N_ITER = 1
        for values in param_distributions.values():
            N_ITER *= len(values)

    # Preprocessing stays inside the pipeline so it is refitted in each CV fold.
    model_pipeline = Pipeline([
        ("prep", preprocessor(TARGET)),
        ("model", classifier),
    ])

    # ======================================================================
    # Randomized search for the best hyperparameters.
    # ======================================================================

    search = RandomizedSearchCV(
        model_pipeline,
        param_distributions,
        n_iter=N_ITER,
        cv=cv,
        scoring="f1_macro",
        refit=True,
        return_train_score=False,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=2,
    )

    search.fit(X_train, y_train)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    best_model = search.best_estimator_
    best_params = {
        name.replace("model__", ""): value
        for name, value in search.best_params_.items()
    }
    tested_param_sets = [
        {
            name.replace("model__", ""): value
            for name, value in params.items()
        }
        for params in search.cv_results_["params"]
    ]
    y_pred = best_model.predict(X_test)
    train_accuracy = accuracy_score(y_train, best_model.predict(X_train))
    test_accuracy = accuracy_score(y_test, y_pred)
    test_macro_f1 = f1_score(y_test, y_pred, average="macro")


    # ======================================================================
    # Saving model, predictions, and metrics.
    # ======================================================================

    # Here we use the search timestamp to generate a unique name for this run.
    hyperparameter_count = len(param_distributions)
    tested_combination_count = len(search.cv_results_["params"])
    output_prefix = (
        f"categorization_{MODEL_TYPE}_{timestamp}_"
        f"{hyperparameter_count}hyperparams_{tested_combination_count}tested"
    )

    # Save the model
    joblib.dump(best_model, f"models/{output_prefix}_best.joblib", compress=3)
    pd.DataFrame(search.cv_results_).to_csv(
        f"results/{output_prefix}_tuning.csv",
        index=False,
    )

    # Save predictions
    pd.DataFrame({
        "y_true": y_test.to_numpy(),
        "y_pred": y_pred,
    }).to_csv(f"results/{output_prefix}_test_predictions.csv", index=False)

    # Save metrics
    metrics = {
        "best_params": best_params,
        "best_cv_macro_f1": float(search.best_score_),
        "train_accuracy": float(train_accuracy),
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(test_macro_f1),
    }

    with open(
        f"results/{output_prefix}_metrics.json",
        "w",
        encoding="utf-8",
    ) as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    # Records the details of this parameter search so it can be done in parts without losing track of what parameters have already been tested.
    with open("cat_history.txt", "a", encoding="utf-8") as history_file:
        history_file.write(f"Timestamp: {timestamp}\n")
        history_file.write(f"Model type: {MODEL_TYPE}\n")
        history_file.write(
            f"Tested parameter combinations ({len(tested_param_sets)}):\n"
        )
        for params in tested_param_sets:
            history_file.write(f"  {params}\n")
        history_file.write(f"Best parameters: {best_params}\n\n")

    # Done!
    print(
        f"{MODEL_TYPE} model and results saved. "
        "Run categorization_v2_results.py to view metrics and plots."
    )

    return

# Running time!
run_categorization_v2(MODEL_TYPE="hist_gradient_boosting", CUSTOM_PARAMS=True, CUSTOM_PARAM_DISTRIBUTIONS={
        "hist_gradient_boosting": {
            "model__max_iter": [100],
            "model__learning_rate": [0.03, 0.06, 0.1],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [20, 50, 100],
            "model__l2_regularization": [0.0, 1.0, 10.0],
        }
        })
run_categorization_v2(MODEL_TYPE="hist_gradient_boosting", CUSTOM_PARAMS=True, CUSTOM_PARAM_DISTRIBUTIONS={
        "hist_gradient_boosting": {
            "model__max_iter": [200],
            "model__learning_rate": [0.03, 0.06, 0.1],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [20, 50, 100],
            "model__l2_regularization": [0.0, 1.0, 10.0],
        }
        })
run_categorization_v2(MODEL_TYPE="hist_gradient_boosting", CUSTOM_PARAMS=True, CUSTOM_PARAM_DISTRIBUTIONS={
        "hist_gradient_boosting": {
            "model__max_iter": [300],
            "model__learning_rate": [0.03, 0.06, 0.1],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [20, 50, 100],
            "model__l2_regularization": [0.0, 1.0, 10.0],
        }
        })