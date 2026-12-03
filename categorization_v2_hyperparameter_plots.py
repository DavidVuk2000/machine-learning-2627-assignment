from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


TOP_N_CONFIGURATIONS = 20
RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIGURES_DIR = Path(__file__).resolve().parent / "temp_figures"

MODEL_PARAMETERS = {
    "hist_gradient_boosting": {
        "max_iter": "it",
        "learning_rate": "lr",
        "max_leaf_nodes": "nodes",
        "min_samples_leaf": "min",
        "l2_regularization": "l2",
    },
    "random_forest": {
        "n_estimators": "trees",
        "max_depth": "depth",
        "max_features": "feat",
        "min_samples_leaf": "min",
    },
}
MODEL_LABELS = {
    "hist_gradient_boosting": "Hist Gradient Boosting",
    "random_forest": "Random Forest",
}
SCORE_COLUMNS = {"mean_test_score", "std_test_score"}


def load_tuning_results(file_names: list[str], model_type: str) -> pd.DataFrame:
    if model_type not in MODEL_PARAMETERS:
        raise ValueError(f"Unsupported model type: {model_type}")
    if not file_names:
        raise ValueError(f"Provide at least one {MODEL_LABELS[model_type]} tuning file.")

    results = pd.concat(
        [pd.read_csv(RESULTS_DIR / name) for name in file_names],
        ignore_index=True,
    )
    required_columns = SCORE_COLUMNS | {
        f"param_model__{parameter}"
        for parameter in MODEL_PARAMETERS[model_type]
    }
    missing_columns = required_columns.difference(results.columns)
    if missing_columns:
        raise ValueError(f"Tuning files are missing columns: {sorted(missing_columns)}")

    results.columns = [
        column.removeprefix("param_model__")
        if column.startswith("param_model__")
        else column
        for column in results.columns
    ]
    return results


def _format_parameter(value: object) -> str:
    if pd.isna(value):
        return "None"
    if isinstance(value, (int, float)):
        return f"{value:g}"
    return str(value)


def plot_top_configurations(
    results: pd.DataFrame,
    model_type: str,
) -> plt.Figure:
    top = results.nlargest(TOP_N_CONFIGURATIONS, "mean_test_score")
    top = top.sort_values("mean_test_score", ascending=False)
    colors = [
        "#d62728" if index == top.index[0] else "black"
        for index in top.index
    ]
    y_positions = range(len(top))
    parameters = MODEL_PARAMETERS[model_type]
    parameter_names = list(parameters)

    fig, (ax, params_ax) = plt.subplots(
        1,
        2,
        figsize=(11, max(6, len(top) * 0.4)),
        sharey=True,
        constrained_layout=True,
        gridspec_kw={"width_ratios": [3.5, 2.5], "wspace": 0.04},
    )
    for score, y_position, score_std, color in zip(
        top["mean_test_score"],
        y_positions,
        top["std_test_score"],
        colors,
    ):
        ax.errorbar(
            score,
            y_position,
            xerr=score_std,
            fmt="none",
            ecolor=color,
            capsize=3,
            elinewidth=1.5,
        )
    ax.scatter(
        top["mean_test_score"],
        y_positions,
        c=colors,
        s=60,
        zorder=3,
    )
    ax.set_yticks(y_positions, [str(rank) for rank in range(1, len(top) + 1)])
    ax.tick_params(axis="y", labelsize=16)
    ax.tick_params(axis="x", labelsize=16)
    ax.set_ylabel("Rank", fontsize=18)
    ax.set_xlabel("Mean 5-fold CV macro-F1 (±1 std. dev.)", fontsize=17)
    ax.grid(axis="x", alpha=0.25)
    ax.invert_yaxis()
    params_ax.set_xlim(-0.5, len(parameter_names) - 0.5)
    params_ax.set_xticks(range(len(parameter_names)), list(parameters.values()))
    params_ax.xaxis.tick_top()
    params_ax.tick_params(
        axis="x",
        labelsize=16,
        length=0,
        labeltop=True,
        labelbottom=False,
        top=False,
        bottom=False,
        pad=8,
    )
    params_ax.tick_params(axis="y", left=False, labelleft=False)
    params_ax.grid(axis="y", alpha=0.15)
    params_ax.set_axisbelow(True)
    for spine in params_ax.spines.values():
        spine.set_visible(False)

    for row_index, row in enumerate(top.itertuples()):
        for column_index, parameter in enumerate(parameter_names):
            params_ax.text(
                column_index,
                row_index,
                _format_parameter(getattr(row, parameter)),
                ha="center",
                va="center",
                fontsize=16,
            )

    fig.suptitle(
        f"Top {len(top)} {MODEL_LABELS[model_type]} configurations",
        fontsize=20,
    )
    return fig


def plot_score_spread(
    results: pd.DataFrame,
    model_type: str,
) -> plt.Figure:
    parameter = (
        "max_iter"
        if model_type == "hist_gradient_boosting"
        else "n_estimators"
    )
    values = sorted(results[parameter].dropna().unique())
    scores_by_value = [
        results.loc[results[parameter] == value, "mean_test_score"].dropna()
        for value in values
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(
        scores_by_value,
        tick_labels=[_format_parameter(value) for value in values],
        showmeans=True,
        meanprops={
            "marker": "^",
            "markerfacecolor": "#2ca02c",
            "markeredgecolor": "#2ca02c",
        },
    )
    legend_handles = [
        Line2D(
            [],
            [],
            marker="^",
            linestyle="none",
            color="#2ca02c",
            label="Mean",
        )
    ]
    if model_type == "hist_gradient_boosting":
        legend_handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markerfacecolor="none",
                markeredgecolor="black",
                label="Outliers",
            )
        )
    ax.legend(handles=legend_handles, loc="upper left")
    ax.set_xlabel(f"{parameter} ({MODEL_LABELS[model_type]})")
    ax.set_ylabel("Mean 5-fold cross-validation macro-F1")
    ax.set_title("CV score spread across tested configurations")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def show_hyperparameter_plots(
    hist_gradient_boosting_files: list[str],
    random_forest_files: list[str],
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model_files = {
        "hist_gradient_boosting": hist_gradient_boosting_files,
        "random_forest": random_forest_files,
    }

    for model_type, file_names in model_files.items():
        results = load_tuning_results(file_names, model_type)
        figures = {
            "top_configurations": plot_top_configurations(results, model_type),
            "score_spread": plot_score_spread(results, model_type),
        }
        for name, figure in figures.items():
            output_path = (
                FIGURES_DIR / f"categorization_{model_type}_{name}.png"
            )
            figure.savefig(output_path, dpi=300, bbox_inches="tight")
            print(f"Saved {output_path}")

    plt.show()


if __name__ == "__main__":
    show_hyperparameter_plots(
        [
            "categorization_hist_gradient_boosting_20261130_195921_5hyperparams_81tested_tuning.csv",
            "categorization_hist_gradient_boosting_20261130_220655_5hyperparams_81tested_tuning.csv",
            "categorization_hist_gradient_boosting_20261201_014120_5hyperparams_81tested_tuning.csv",
        ],
        [
            "categorization_random_forest_20261130_104631_4hyperparams_192tested_tuning.csv",
        ],
    )
