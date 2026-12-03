"""Introduction to Machine Learning - practical assignment
Group 4: Lindeboom, Spanoudakis and Vuk
Leiden Institute of Advanced Computer Science

Used-car sales data set: cleaning, regression, classification and figures.
All experiments and plots of the report are produced by this single file.

How to run
    1. Put data.csv (the car sales data set) in the same folder as this file.
    2. Install: numpy, pandas, matplotlib, seaborn, scikit-learn, xgboost, shap
    3. python Final_submission.py

The parts to run are chosen with the RUN switches below. By default every part
runs, so all results are reproduced from scratch. The training parts save their models to models/ and their
scores to results/; the figure parts only read those saved files back, so the
figures can be remade without retraining by switching the training parts off.
All randomness is fixed with random_state=42.

Contents
    Part 1 - Data cleaning and preprocessing (shared by regression and classification)
    Part 1b - Data exploration: EDA figures before and after cleaning
    Part 1c - Unsupervised learning: PCA + K-means on the cleaned data
    Part 2 - Regression: training and evaluation (target: sale_price)
    Part 3 - Regression: figures and SHAP
    Part 4 - Classification: training and evaluation (target: body_style)
    Part 5 - Classification: per-class results, confusion matrix, feature importance
    Part 6 - Classification: hyperparameter tuning figures
    Main   - runs the parts selected in RUN
"""

import os
import json
import math
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns                         # boxplots in the data exploration
import shap                                  # SHAP beeswarm plots to interpret the regression model
from xgboost import XGBRegressor              # for the XGBoost model

from sklearn.base import clone
from sklearn.cluster import KMeans            # clustering for the unsupervised part
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA          # dimensionality reduction for the unsupervised part
from sklearn.dummy import DummyRegressor      # the simple predictor that always predicts the median of the training set (baseline)
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge        # for the baseline linear regression model (Ridge Linear Regression model)
from sklearn.metrics import silhouette_score  # how clearly the K-means clusters are separated (evaluate the differnet number of k)
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, f1_score, recall_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.model_selection import (         # data split, cross-validation and hyperparameter tuning
    train_test_split, KFold, StratifiedKFold,
    cross_validate, cross_val_score, GridSearchCV, RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

warnings.filterwarnings("ignore")


# Which parts to run (see "How to run" above)
RUN = {
    "exploration":                True,   # Part 1b: EDA figures and statistics
    "unsupervised":               True,   # Part 1c: PCA + K-means figure
    "regression":                True,   # Part 2: trains Dummy, Ridge, Random Forest, XGBoost (All 4 models)
    "regression_plots":           True,   # Part 3: needs the files saved by Part 2 (the joblib files)
    "classification":             True,   # Part 4: trains Random Forest and HistGradientBoosting
    "classification_results":     True,   # Part 5: needs the files saved by Part 4 
    "classification_tuning_plots": True,  # Part 6: needs the files saved by Part 4
}

# Saved classification runs that are reported in the paper. These are used by
# Parts 5 and 6 when Part 4 is switched off; when Part 4 runs, its new runs are used.
CLASSIFICATION_RF_RUNS = ["categorization_random_forest_20261130_104631_4hyperparams_192tested"]
CLASSIFICATION_HGB_RUNS = ["categorization_hist_gradient_boosting_20261130_195921_5hyperparams_81tested",
                           "categorization_hist_gradient_boosting_20261130_220655_5hyperparams_81tested",
                           "categorization_hist_gradient_boosting_20261201_014120_5hyperparams_81tested"]


# ============================================================================
# PART 1 - Data cleaning and preprocessing
# clean_raw: fixed rules on the whole data set, before the split.
# split_data: 80/20 train-test split; z-score outlier removal on the training part only.
# preprocessor: imputation, scaling and encoding, used inside every model Pipeline.
# ============================================================================


target_options = ["sale_price", "body_style"]
numerical_columns = ["mileage", "year", "engine_cylinders", "sale_price"]
catagorical_columns_20 = ["fuel_type", "body_style", "vehicle_condition", "gearbox", "drive_type", "color", "vehicle_size", "title", "engine_cylinders_status"]
catagorical_columns_other = ["brand", "location", "vehicle_model", "region"]


# printing all column names

# Cleaning before splitting
def clean_raw(df, target):
    df = pd.DataFrame(df)
    df = df.drop(columns=["Unnamed: 0"], errors="ignore").copy() # dropping unnamed: 0, the index column
    df = df.dropna(subset=[target]) 
    df = df.drop_duplicates() 

    # fixed rules for impossible values (applied to all rows, before the split)
    df = df[(df["sale_price"] >= 500) & (df["sale_price"] <= 300_000)]
    df = df[~(df["mileage"] > 500_000)]                                   # impossible mileage; ~ keeps NaN mileage

    cylinders = df["engine_cylinders"].str.extract(r"(\d+)", expand=False).astype(float) # converting the engine column
    df["engine_cylinders_status"] = np.where(cylinders.isna(), "Unknown", "Known")
    df["engine_cylinders"] = cylinders

    df["sale_price"] = np.log1p(df["sale_price"]) # log transforming the target value 
    return df

#Cleaning the numerical data
def clean_data_zscore(X, y, target):
    if target == "sale_price":
        z_price = (y - y.mean()) / y.std()
        z_mileage = (X["mileage"] - X["mileage"].mean()) / X["mileage"].std()

        out_price = z_price.abs() > 3
        out_mileage = z_mileage.abs() > 3
        remove = out_price | out_mileage

        return X[~remove], y[~remove]

    else:
        z_price = (X["sale_price"] - X["sale_price"].mean()) / X["sale_price"].std()
        z_mileage = (X["mileage"] - X["mileage"].mean()) / X["mileage"].std()

        out_price = z_price.abs() > 3
        out_mileage = z_mileage.abs() > 3

        remove = out_price | out_mileage

        return X[~remove], y[~remove]

def split_data(data, target):
    df = clean_raw(data, target)
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train, y_train = clean_data_zscore(X_train, y_train, target)
    return X_train, X_test, y_train, y_test

def preprocessor(target):
    num_features = [col for col in numerical_columns if col != target]
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    transformers = [("num", num, num_features)]

    categorical_features = [col for col in catagorical_columns_20 if col != target]
    low = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False))])
    transformers.append(("low", low, categorical_features))

    cat_high_features = [col for col in catagorical_columns_other if col != target]
    high = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("target", TargetEncoder(target_type="auto", smooth="auto", cv=5, shuffle=True, random_state=42))])
    transformers.append(("high", high, cat_high_features))

    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)



# ============================================================================
# PART 1b - Data exploration and visualisation of the cleaning steps (EDA)
# File for visualizing the cleaning process of the data and the data exploration using figures and printing the information
# Only makes figures and prints statistics for the report; the models use Part 1.
# Figures go to Figures/DataVisualization/.
# ============================================================================

def run_exploration():
    """Print the data set statistics and save the EDA figures (before and after cleaning)."""
    os.makedirs("Figures/DataVisualization", exist_ok=True)
    with plt.rc_context():   # the font sizes set below only apply to the EDA figures
        size_text = 18   # change this one number to scale all text
        plt.rcParams.update({
            'font.size':        size_text,        # base size (text, annotations)
            'axes.titlesize':   size_text + 2,    # subplot titles
            'axes.labelsize':   size_text,        # x and y axis labels
            'xtick.labelsize':  size_text - 2,    # tick numbers
            'ytick.labelsize':  size_text - 2,
            'legend.fontsize':  size_text - 2,
            'figure.titlesize': size_text - 2,    # fig.suptitle
        })

        df=pd.read_csv("data.csv")

        # --- DATA EXPLORATION/DESCRIPTION ---
        column_names = df.columns
        print("Column names in the dataset: \n", column_names)
        print("Shape of the dataset: \n", df.shape)
        shape_for = df.shape

        df = df.drop(columns=["Unnamed: 0"], errors="ignore").copy() # dropping unnamed: 0, the index column

        # Filtering the missing values
        missing_values = df.isnull().sum()
        print("Missing values in each column: \n" , missing_values)
        print("Double rows for df: \n", df.duplicated().sum())
        print("Shape of the dataset: \n", df.shape)

        # NUMERICAL COLUMNS
        # making correlation matrix with only the numeric columns
        numeric_df = df.select_dtypes(include=['float64', 'int64'])
        num_cols = numeric_df.columns
        # removing the index row called 'Unnamed: 0' (this is the index column)
        print("Numeric columns in the dataset: \n", numeric_df.columns)
        print("Basic statistics of the numerical columns:\n", numeric_df.describe())
        print("Double rows for numerical values: \n", numeric_df.duplicated().sum())
        median_rows = numeric_df.median()
        print(median_rows)
        print((numeric_df == 0).sum())

        # CATIGORICAL COLUMNS
        # Looking at the unique values in the categorical columns
        classes_df = df.select_dtypes(include=['object'])
        cat_cols = classes_df.columns
        classes_df_20 = classes_df.loc[:, classes_df.nunique() <= 20] # Selecting all rows and only the columns with less than or equal to 20 unique values (for shape plot)

        # Before cleaning visualization! 
        # making a very large overall vieuw of the raw data
        TOP_N = 15                                  
        log_x_cols = ["sale_price", "mileage"]     

        num_plot_cols = list(numeric_df.columns)                                         
        low_card_cols = list(classes_df_20.columns)                                      
        high_card_cols = [c for c in classes_df.columns if c not in classes_df_20.columns]  

        panels = ([(c, "num") for c in num_plot_cols]
                  + [(c, "low") for c in low_card_cols]
                  + [(c, "high") for c in high_card_cols])

        colors = {"num": "steelblue", "low": "seagreen", "high": "darkorange"}

        fig, axes = plt.subplots(4, 4, figsize=(24, 20))
        axes = axes.ravel()

        for ax, (col, kind) in zip(axes, panels):
            if kind == "num":
                data = numeric_df[col].dropna()
                if col in log_x_cols:
                    data = data[data > 0]                       # log scale can't show 0
                    bins = np.logspace(np.log10(data.min()), np.log10(data.max()), 31) # binning in log space
                    ax.hist(data, bins=bins, edgecolor="black", alpha=0.7, color=colors[kind])
                    ax.set_xscale("log")
                    ax.set_xlabel(f"{col} (log scale)")
                else:
                    ax.hist(data, bins=30, edgecolor="black", alpha=0.7, color=colors[kind])
                    ax.set_xlabel(col)
                ax.set_title(col)
            else:
                counts = classes_df[col].fillna("missing").value_counts()   # show missing values as missing
                n_unique = len(counts)
                if kind == "high":
                    counts = counts.head(TOP_N)
                    ax.set_title(f"{col} (top {TOP_N} of {n_unique:,})")
                else:
                    ax.set_title(f"{col} ({n_unique} unique)")
                ax.bar(counts.index.astype(str), counts.values,
                       edgecolor="black", alpha=0.7, color=colors[kind])
                ax.tick_params(axis="x", rotation=45, labelsize=15)
                plt.setp(ax.get_xticklabels(), ha="right")
            ax.set_ylabel("Frequency")

        plt.tight_layout()
        plt.savefig("Figures/DataVisualization/overview_histograms.png", dpi=200, bbox_inches="tight")
        plt.show()


        # Removing impossible and filler values
        df = df[(df["sale_price"] >= 500) & (df["sale_price"] <= 300_000)]
        df = df[~(df["mileage"] > 500_000)]  

        shape_after = df.shape
        print(f"Removed lines impossible and filler values: \n", shape_for[0] - shape_after[0])
        print(shape_after)

        # Making only numeric and categorical columns
        numeric_df = df.select_dtypes(include=['float64', 'int64'])
        classes_df = df.select_dtypes(include=['object'])
        cat_cols = classes_df.columns
        classes_df_20 = classes_df.loc[:, classes_df.nunique() <= 20]

        # Getting the information about the features
        rows = []
        for col in classes_df.columns:
            counts = df[col].value_counts()          
            n_missing = df[col].isnull().sum()
            top_count = counts.iloc[0]
            rows.append({
                "feature": col,
                "n_unique": df[col].nunique(),
                "most_frequent": counts.index[0],
                "count": top_count,
                "percent": round(top_count / len(df) * 100, 2),
                "n_missing": n_missing,
                "percent_missing": round(n_missing / len(df) * 100, 2),
            })
        cat_summary = pd.DataFrame(rows).sort_values("percent", ascending=False)
        print(cat_summary.to_string(index=False))
        print("Double rows for catagorical values: \n", classes_df.duplicated().sum())

        # Boxplot for less than 10 unique values with sales price as target value
        fig, axes = plt.subplots(3, 3, figsize=(18, 14))
        for ax, col in zip(axes.ravel(), classes_df_20.columns):
            plot_df = classes_df_20[[col]].copy()               # double brackets: keeps a DataFrame
            plot_df[col] = classes_df_20[col].fillna("missing")   # NaN as its own box
            plot_df["price"] = df["sale_price"]

            # sort boxes by median price
            order = plot_df.groupby(col)["price"].median().sort_values().index

            sns.boxplot(data=plot_df, x=col, y="price", order=order,
                        ax=ax, showfliers=True, color="steelblue")
            ax.set_title(col)
            ax.set_ylabel("sale price")
            #ax.set_yscale("log")
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=45, labelsize=15)
            plt.setp(ax.get_xticklabels(), ha="right")

        plt.tight_layout()
        plt.savefig("Figures/DataVisualization/boxplots_before.png", dpi=250, bbox_inches="tight")
        plt.show()



        # -- NUMERICAL DATA PROCESSING --
        # Filling the missing values with the median of the numerical column
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        n_before = len(df[num_cols])

        # Outlier detection z-score
        df['sale_price'] = np.log1p(df['sale_price'])
        z_score_sale_price = (df['sale_price'] - df['sale_price'].mean()) / df['sale_price'].std()
        z_score_mileage = (df['mileage'] - df['mileage'].mean()) / df['mileage'].std()
        df = df[(np.abs(z_score_sale_price) <= 3) & (np.abs(z_score_mileage) <= 3)].copy()  # Filter out extreme values based on z-score

        # Number of engine cylinders processing
        print(df["engine_cylinders"])
        # Converting a catagroical column to a numerical column due to intrinstic order
        df["engine_cylinders"] = df["engine_cylinders"].str.extract(r"(\d+)", expand=False).astype(float)
        df["engine_cylinders_status"] = np.where(df["engine_cylinders"].isna(), "Unknown", "Known")
        df["engine_cylinders"] = df["engine_cylinders"].fillna(df["engine_cylinders"].median())

        # Histograms of the numerical values after cleaning with z-score
        numeric_df_after = df.select_dtypes(include=['float64', 'int64'])
        n_after = len(numeric_df_after)
        n = len(numeric_df_after.columns)
        ncols = 2
        nrows = math.ceil(n / ncols)

        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 5 * nrows))
        axes = np.atleast_1d(axes).flatten()     

        for i, column in enumerate(numeric_df_after.columns):
            ax = axes[i]
            data = numeric_df_after[column].dropna()

            if column == 'sale_price':
                data = data[data > 0]                       # log scale can't show 0
                bins = np.logspace(np.log10(data.min()), np.log10(data.max()), 31)
                ax.hist(data, bins=bins, edgecolor='black', alpha=0.7)
                #ax.set_xscale('log')
                ax.set_xlabel(f"{column} (log scale)")
            else:
                ax.hist(data, bins=30, edgecolor='black', alpha=0.7)
                ax.set_xlabel(column)

            ax.set_title(f"Histogram of {column}")
            ax.set_ylabel("Frequency")

        plt.tight_layout()
        plt.savefig("Figures/DataVisualization/histograms_numerical_after.png", dpi=250, bbox_inches="tight")
        plt.show()

        print("Amount of outliers removed: \n", n_before - n_after)

        # -- CATIGORICAL DATA PROCESSING --
        df[cat_cols] = df[cat_cols].fillna("missing")

        # Looking at the unique values in the categorical columns
        classes_df = df.select_dtypes(include=['object'])
        cat_cols = classes_df.columns
        classes_df_20 = classes_df.loc[:, classes_df.nunique() <= 20] # Selecting all rows and only the columns with < 20 unique values 

        # Looking at the information of the catagorical columns after processing
        rows = []
        for col in classes_df.columns:
            counts = df[col].value_counts()          
            n_missing = df[col].isnull().sum()
            top_count = counts.iloc[0]
            rows.append({
                "feature": col,
                "n_unique": df[col].nunique(),
                "most_frequent": counts.index[0],
                "count": top_count,
                "percent": round(top_count / len(df) * 100, 2),
                "n_missing": n_missing,
                "percent_missing": round(n_missing / len(df) * 100, 2),
            })

        cat_summary = pd.DataFrame(rows).sort_values("percent", ascending=False)
        print(cat_summary.to_string(index=False))
        print("Double rows for catagorical values: \n", classes_df.duplicated().sum())

        # Boxplot for less than 10 unique values with sales price as target value after processing
        fig, axes = plt.subplots(3, 3, figsize=(18, 14))
        for ax, col in zip(axes.ravel(), classes_df_20.columns):
            plot_df = classes_df_20[[col]].copy()              
            plot_df[col] = classes_df_20[col].fillna("missing")   # filling missing values with missing label
            plot_df["price"] = df["sale_price"]

            # sorting the boxes by their median
            order = plot_df.groupby(col)["price"].median().sort_values().index

            sns.boxplot(data=plot_df, x=col, y="price", order=order,
                        ax=ax, showfliers=True, color="steelblue")
            ax.set_title(col)
            ax.set_xlabel("")
            ax.set_ylabel("sale price")
            ax.tick_params(axis="x", rotation=45, labelsize=15)
            plt.setp(ax.get_xticklabels(), ha="right")

        plt.tight_layout()
        plt.savefig("Figures/DataVisualization/boxplots_after.png", dpi=250, bbox_inches="tight")
        plt.show()

        # Trying one hot encoder and target encoder on the catagorical data
        num_cols = ["mileage", "year", "engine_cylinders"]
        cat_cols_20 = list(classes_df_20.columns)    
        catagorical_columns_other = ["brand", "location", "vehicle_model", "region"]

        pre = ColumnTransformer(
            [
                ("num", StandardScaler(), num_cols),
                ("cat_ohe", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat_cols_20),
                ("cat_te", TargetEncoder(), catagorical_columns_other )

            ],
            remainder="drop",
        )


# ============================================================================
# PART 1c - Unsupervised learning: PCA + K-means on the cleaned data
# Outliers were already removed with the z-score rule (Part 1), so here we use
# dimensionality reduction (PCA) and clustering (K-means) to see whether clear clusters
# appear in the cleaned data, and what they mean.
# Figure goes to Figures/unsupervised/. 
# ============================================================================

def run_unsupervised():
    """PCA + K-means on the whole cleaned data set: do clear clusters appear?"""
    os.makedirs("Figures/unsupervised", exist_ok=True)

    # the whole data set after cleaning: the fixed rules (clean_raw) and the z-score
    # outlier removal, applied to all rows (no train-test split, nothing is trained here)
    df = clean_raw(pd.read_csv("data.csv"), "sale_price")
    X_clean, y_clean = clean_data_zscore(df.drop(columns=["sale_price"]), df["sale_price"], "sale_price")
    cars = X_clean.assign(sale_price=y_clean)               # sale_price is log1p(price)

    # engine_cylinders is left out: a third of it is missing, and filling it with the
    # median makes artificial stripes instead of real groups
    features = ["mileage", "year", "sale_price"]
    X = StandardScaler().fit_transform(cars[features].fillna(cars[features].median()))

    # PCA to two dimensions, only to be able to look at the data
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_
    print("PCA loadings:\n", pd.DataFrame(pca.components_.T, index=features, columns=["PC1", "PC2"]).round(2))

    # K-means for k = 2..8; the silhouette score says how clearly the clusters are separated
    # (1 = perfectly separated, 0 = clusters overlap)
    ks = range(2, 9)
    silhouettes = []
    for k in ks:
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
        silhouettes.append(silhouette_score(X, labels, sample_size=10000, random_state=42))
    best_k = ks[int(np.argmax(silhouettes))]
    print("silhouette per k:", dict(zip(ks, np.round(silhouettes, 3))), "-> best k =", best_k)

    labels = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit_predict(X)

    # what each cluster means: median year, mileage and price
    profile = cars.assign(cluster=labels).groupby("cluster").agg(
        n=("year", "size"),
        year=("year", "median"),
        mileage=("mileage", "median"),
        price=("sale_price", lambda s: np.expm1(s).median()),
    ).sort_values("price")
    print(profile.round(0).to_string())

    # ---- the figure ----
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
    color_of = dict(zip(profile.index, colors))             # cheapest cluster first
    fig, (ax, ax_sil) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2, 1]})

    # largest clusters first, so the small ones are drawn on top and stay visible
    for c, row in profile.sort_values("n", ascending=False).iterrows():
        m = labels == c
        small = row.n < 0.1 * len(labels)                   # small clusters: bigger, more opaque points
        ax.scatter(X_pca[m, 0], X_pca[m, 1], s=8 if small else 2, alpha=0.8 if small else 0.3,
                   color=color_of[c], linewidths=0,
                   label=f"{row.year:.0f}, {row.mileage / 1000:.0f}k miles, "
                         f"${row.price / 1000:.1f}k  (n={row.n:,.0f})")
    ax.set_ylim(top=ax.get_ylim()[1] + 2.5)                 # room for the legend above the points
    legend = ax.legend(title="Cluster medians: year, mileage, price", frameon=False, markerscale=4,
                       loc="upper right", fontsize=9, title_fontsize=9)
    for handle in legend.legend_handles:                    # solid markers in the legend
        handle.set_alpha(1)
        handle.set_sizes([30])
    ax.set_title(f"(a) PCA of the cleaned data, coloured by K-means cluster (k={best_k})", loc="left")
    ax.set_xlabel(f"PC1 ({explained[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({explained[1]:.0%} of variance)")

    ax_sil.plot(list(ks), silhouettes, "o-", color="#2a78d6", linewidth=2)
    ax_sil.plot(best_k, max(silhouettes), "o", color="#eb6834", markersize=10, zorder=3)
    ax_sil.set_ylim(0, 1)
    ax_sil.set_title("(b) How clear are the clusters?", loc="left")
    ax_sil.set_xlabel("Number of clusters k")
    ax_sil.set_ylabel("Silhouette score")

    for a in (ax, ax_sil):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color="#e5e4df", linewidth=0.6)
        a.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig("Figures/unsupervised/pca_kmeans_clusters.png", dpi=200)
    plt.close(fig)
    print("saved Figures/unsupervised/pca_kmeans_clusters.png")


# ============================================================================
# PART 2 - Regression: training and evaluation
# Regression: predict the car price (log1p of sale_price)
# Models: Dummy (floor), Ridge (linear baseline), Random Forest, XGBoost
# Every model: 5-fold CV on the training set + one evaluation on the untouched test set.
# tuning is done with GridSearchCV (Ridge) or RandomizedSearchCV (RF, XGB). 
# ============================================================================

def run_regression():
    """Train and evaluate the regression models; save models to models/ and scores to results/."""
    # ======================================================================
    # 1. Setup
    # ======================================================================
    TARGET = "sale_price"
    RANDOM_STATE = 42
    N_ITER_RF = 20      # random-search combinations for Random Forest
    N_ITER_XGB = 30     # random-search combinations for XGBoost     

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    raw = pd.read_csv("data.csv")
    X_train, X_test, y_train, y_test = split_data(raw, TARGET)   # y is already log1p(price)
    print("Train:", X_train.shape, "| Test:", X_test.shape)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)   # same folds for every model

    # metrics computed in every CV fold (sklearn reports errors as negative numbers)
    SCORING = {"r2": "r2", "mse": "neg_mean_squared_error", "mae": "neg_mean_absolute_error"}

    cv_rows = []        # one row per model for the CV table
    test_rows = []      # one row per model for the test table
    best_params = {}    # best hyperparameters of the tuned models
    predictions = pd.DataFrame({"y_true_log": y_test.values,
                                "y_true_$": np.expm1(y_test.values)})


    # ======================================================================
    # Helper functions (same calculation for every model)
    # ======================================================================
    def cv_summary(name, cv_result):
        """Mean CV scores from cross_validate(); errors turned back into positive numbers."""
        return {"model": name,
                "CV_R2_log": cv_result["test_r2"].mean(),
                "CV_R2_std": cv_result["test_r2"].std(),
                "train_R2_log": cv_result["train_r2"].mean(),          # for the overfitting check
                "CV_MSE_log": -cv_result["test_mse"].mean(),
                "CV_MAE_log": -cv_result["test_mae"].mean()}


    def search_summary(name, search):
        """Same numbers as cv_summary, but taken from the best combination of a grid/random search."""
        res, i = search.cv_results_, search.best_index_
        return {"model": name,
                "CV_R2_log": res["mean_test_r2"][i],
                "CV_R2_std": res["std_test_r2"][i],
                "train_R2_log": res["mean_train_r2"][i],
                "CV_MSE_log": -res["mean_test_mse"][i],
                "CV_MAE_log": -res["mean_test_mae"][i]}


    def test_summary(name, model):
        """Predict the test set once; metrics on the log scale and in dollars."""
        pred_log = model.predict(X_test)
        true_price, pred_price = np.expm1(y_test), np.expm1(pred_log)  # back from log1p to dollars
        predictions[f"{name}_pred_log"] = pred_log
        predictions[f"{name}_pred_$"] = pred_price
        return {"model": name,
                "test_R2_log": r2_score(y_test, pred_log),
                "test_MSE_log": mean_squared_error(y_test, pred_log),
                "test_RMSE_$": np.sqrt(mean_squared_error(true_price, pred_price)),
                "test_MAE_$": mean_absolute_error(true_price, pred_price)}


    def clean_params(params):
        """Remove the 'model__' prefix that the Pipeline adds to parameter names."""
        return {k.replace("model__", ""): v for k, v in params.items()}


    # ======================================================================
    # 2. Dummy regressor (always predicts the median) - the baseline model. we dont tune anything here.
    # ======================================================================
    print("\n--- Dummy ---")
    dummy = Pipeline([("prep", preprocessor(TARGET)),
                      ("model", DummyRegressor(strategy="median"))])

    dummy_cv = cross_validate(dummy, X_train, y_train, cv=cv, scoring=SCORING, return_train_score=True)
    cv_rows.append(cv_summary("Dummy", dummy_cv))

    dummy.fit(X_train, y_train)                         # refit on the full training set
    test_rows.append(test_summary("Dummy", dummy))
    joblib.dump(dummy, "models/dummy.joblib")
    print(cv_rows[-1], "\n", test_rows[-1])


    # ======================================================================
    # 3. Ridge regression - linear baseline (only alpha is tuned here)
    # ======================================================================
    print("\n--- Ridge ---")
    ridge = Pipeline([("prep", preprocessor(TARGET)),
                      ("model", Ridge())])

    ridge_grid = {"model__alpha": [0.1, 1, 10, 100]}    # regularisation strength
    ridge_search = GridSearchCV(ridge, ridge_grid, cv=cv, scoring=SCORING, refit="r2",
                                return_train_score=True, n_jobs=-1)
    ridge_search.fit(X_train, y_train)                  # also refits the best alpha on the full training set

    cv_rows.append(search_summary("Ridge", ridge_search))
    best_params["Ridge"] = clean_params(ridge_search.best_params_)
    test_rows.append(test_summary("Ridge", ridge_search.best_estimator_))
    joblib.dump(ridge_search.best_estimator_, "models/ridge.joblib")
    print("best:", best_params["Ridge"], "\n", cv_rows[-1], "\n", test_rows[-1])


    # ======================================================================
    # 4. Random Forest - tuned with RandomizedSearchCV
    # ======================================================================
    print("\n--- Random Forest ---")
    rf = Pipeline([("prep", preprocessor(TARGET)),
                   ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))])

    rf_grid = {
        "model__n_estimators": [100, 200, 400],          # number of trees
        "model__max_depth": [10, 20, 30, None],          # how deep each tree may grow
        "model__min_samples_leaf": [1, 2, 5, 10],        # min. cars per leaf (higher = smoother)
        "model__max_features": [0.3, 0.5, 0.8, "sqrt"],  # share of features tried at each split
    }
    rf_search = RandomizedSearchCV(rf, rf_grid, n_iter=N_ITER_RF, cv=cv, scoring=SCORING, refit="r2",
                                   return_train_score=True, random_state=RANDOM_STATE,
                                   n_jobs=1)            # the forest itself already uses all cores
    rf_search.fit(X_train, y_train)

    cv_rows.append(search_summary("Random Forest", rf_search))
    best_params["Random Forest"] = clean_params(rf_search.best_params_)
    test_rows.append(test_summary("Random Forest", rf_search.best_estimator_))
    joblib.dump(rf_search.best_estimator_, "models/rf_best.joblib", compress=3)   # compressed: RF files are large
    pd.DataFrame(rf_search.cv_results_).to_csv("results/rf_tuning.csv", index=False)
    print("best:", best_params["Random Forest"], "\n", cv_rows[-1], "\n", test_rows[-1])
    # I saved the models for reproducability in joblib formart. (instead of pickle).

    # ======================================================================
    # 5. XGBoost - tuned with RandomizedSearchCV
    # ======================================================================
    print("\n--- XGBoost ---")
    xgb = Pipeline([("prep", preprocessor(TARGET)),
                    ("model", XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist"))])

    xgb_grid = {
        "model__n_estimators": [300, 600, 1000],         # number of boosting rounds (trees)
        "model__max_depth": [4, 6, 8, 10],               # depth of each tree
        "model__learning_rate": [0.03, 0.05, 0.1],       # how much each new tree corrects
        "model__subsample": [0.7, 0.85, 1.0],            # share of rows used per tree
        "model__colsample_bytree": [0.6, 0.8, 1.0],      # share of features used per tree
        "model__min_child_weight": [1, 5, 10],           # min. weight in a leaf
    }
    xgb_search = RandomizedSearchCV(xgb, xgb_grid, n_iter=N_ITER_XGB, cv=cv, scoring=SCORING, refit="r2",
                                    return_train_score=True, random_state=RANDOM_STATE,
                                    n_jobs=1)           # XGBoost itself already uses all cores
    xgb_search.fit(X_train, y_train)

    cv_rows.append(search_summary("XGBoost", xgb_search))
    best_params["XGBoost"] = clean_params(xgb_search.best_params_)
    test_rows.append(test_summary("XGBoost", xgb_search.best_estimator_))
    joblib.dump(xgb_search.best_estimator_, "models/xgb_best.joblib")
    pd.DataFrame(xgb_search.cv_results_).to_csv("results/xgb_tuning.csv", index=False)
    print("best:", best_params["XGBoost"], "\n", cv_rows[-1], "\n", test_rows[-1])


    # ======================================================================
    # 6. Summary: choose the final model on CV, then show all test scores
    # ======================================================================
    cv_table = pd.DataFrame(cv_rows)
    cv_table["gap_train_minus_CV"] = cv_table["train_R2_log"] - cv_table["CV_R2_log"]   # overfitting check
    test_table = pd.DataFrame(test_rows)

    final_model = cv_table.loc[cv_table["CV_R2_log"].idxmax(), "model"]   # decided on CV, not on test set

    print("\n=== Cross-validation (training set) ===")
    print(cv_table.round(4).to_string(index=False))
    print("\n=== Test set (used once per model) ===")
    print(test_table.round(4).to_string(index=False))
    print(f"\nFinal model (highest CV R2): {final_model}")


    # ======================================================================
    # 7. Save everything needed for the plots and the report.
    # ======================================================================
    cv_table.to_csv("results/cv_scores.csv", index=False)
    test_table.to_csv("results/test_scores.csv", index=False)
    predictions.to_csv("results/test_predictions.csv", index=False)
    with open("results/best_params.json", "w") as f:
        json.dump({"final_model": final_model, "params": best_params}, f, indent=2)

    print("\nSaved: models/*.joblib, results/cv_scores.csv, results/test_scores.csv, "
          "results/test_predictions.csv, results/rf_tuning.csv, results/xgb_tuning.csv, results/best_params.json")


# ============================================================================
# PART 3 - Regression: figures and SHAP
# Regression plots + SHAP 
# All figures go to Figures/regression/.
# Needs: python -m pip install shap --> shap isthe tool that makes the beeswarm plots used for interpreting the model's results
# ============================================================================

def make_regression_plots():
    """Make the regression figures from the files saved by run_regression()."""
    RESULT_DIR = "results"          # output folder of the last regression_final.py run
    MODEL_DIR = "models"            # models of that same run
    OUT = "Figures/regression"      # where the figures are saved
    N_SAMPLE_XGB = 3000             # test cars explained by SHAP for XGBoost
    N_SAMPLE_RF = 300               # fewer for RF: its trees are fully grown, so SHAP is much slower
    os.makedirs(OUT, exist_ok=True)

    BLUE, ORANGE = "#2a78d6", "#eb6834"


    def style(ax, title, xlabel, ylabel):
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)       # remove top/right borders
        ax.grid(color="#e5e4df", linewidth=0.6)               # light grid
        ax.set_axisbelow(True)


    def save(fig, name):
        fig.tight_layout()
        fig.savefig(f"{OUT}/{name}.png", dpi=150)
        plt.close(fig)
        print("saved", f"{OUT}/{name}.png")


    # Load the saved results

    preds = pd.read_csv(f"{RESULT_DIR}/test_predictions.csv")
    with open(f"{RESULT_DIR}/best_params.json") as f:
        FINAL = json.load(f)["final_model"]               # model chosen on CV, e.g. "XGBoost"
    print("Final model:", FINAL)

    true_price = preds["y_true_$"]
    pred_price = preds[f"{FINAL}_pred_$"]


    # 1. Predicted vs actual price (final model) - required by the assignment

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(true_price, pred_price, s=3, alpha=0.25, color=BLUE, linewidths=0)
    lims = [min(true_price.min(), pred_price.min()), max(true_price.max(), pred_price.max())]
    ax.plot(lims, lims, color=ORANGE, linewidth=1.5, label="perfect prediction")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    style(ax, f"{FINAL} - predicted vs actual (test set)", "Actual price ($)", "Predicted price ($)")
    save(fig, "01_predicted_vs_actual")


    # 2. Boxplot of the 5 CV fold scores per model: how stable is each model across folds?


    CV = KFold(n_splits=5, shuffle=True, random_state=42)        # same folds as in regression_final.py
    BOX_MODELS = ["Ridge", "Random Forest", "XGBoost"]

    X_tr, _, y_tr, _ = split_data(pd.read_csv("data.csv"), "sale_price")
    fold_scores = {}
    # Ridge: per-fold scores were not saved, so recompute them (fast) with the saved best settings
    ridge = clone(joblib.load(f"{MODEL_DIR}/ridge.joblib"))      # same settings, untrained
    fold_scores["Ridge"] = cross_val_score(ridge, X_tr, y_tr, cv=CV, scoring="r2", n_jobs=-1)
    # RF and XGBoost: per-fold scores of the best combination are in the tuning files
    for name, file in [("Random Forest", "rf_tuning"), ("XGBoost", "xgb_tuning")]:
        tune = pd.read_csv(f"{RESULT_DIR}/{file}.csv")
        best = tune.loc[tune["rank_test_r2"] == 1].iloc[0]
        fold_scores[name] = best[[f"split{i}_test_r2" for i in range(5)]].astype(float).values

    data = [fold_scores[m] for m in BOX_MODELS]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data, positions=np.arange(len(BOX_MODELS)), widths=0.5, patch_artist=True,
               boxprops={"facecolor": BLUE, "alpha": 0.6, "color": BLUE},
               medianprops={"color": "black"}, whiskerprops={"color": BLUE}, capprops={"color": BLUE},
               flierprops={"markeredgecolor": BLUE})
    for pos, s in enumerate(data):                               # mean +- std above each box
        ax.text(pos, s.max() + 0.002, f"{s.mean():.3f}\n± {s.std():.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(np.arange(len(BOX_MODELS)), BOX_MODELS)
    ax.margins(y=0.15)
    style(ax, "Cross-validation R² per fold (5 folds)", "", "R² on log(price)")
    save(fig, "04b_cv_boxplot")


    # 3. Permutation importance of the final model (original features, test set)

    raw = pd.read_csv("data.csv")
    X_train, X_test, y_train, y_test = split_data(raw, "sale_price")    # same split as training, no training
    model_file = {"XGBoost": "xgb_best", "Random Forest": "rf_best", "Ridge": "ridge", "Dummy": "dummy"}[FINAL]
    model = joblib.load(f"{MODEL_DIR}/{model_file}.joblib")

    perm = permutation_importance(model, X_test, y_test, scoring="r2", n_repeats=5,
                                  random_state=42, n_jobs=-1)
    imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()
    imp_std = pd.Series(perm.importances_std, index=X_test.columns).loc[imp.index]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.index, imp.values, xerr=imp_std.values, color=BLUE)
    style(ax, f"{FINAL} - permutation importance (test set)", "Drop in R² when the feature is shuffled", "")
    ax.grid(axis="y", visible=False)
    save(fig, "09_permutation_importance")
    imp.sort_values(ascending=False).to_csv(f"{RESULT_DIR}/permutation_importance.csv")


    # 4. Built-in feature importance of the final tree model (after encoding)

    if FINAL in ["XGBoost", "Random Forest"]:
        names = model.named_steps["prep"].get_feature_names_out()
        fi = pd.Series(model.named_steps["model"].feature_importances_, index=names).sort_values().tail(20)
        fi.index = [n.split("__", 1)[-1] for n in fi.index]                 # drop the "num__"/"low__" prefixes
        fig, ax = plt.subplots(figsize=(8, 6.5))
        ax.barh(fi.index, fi.values, color=BLUE)
        style(ax, f"{FINAL} - built-in feature importance (top 20)", "Importance", "")
        ax.grid(axis="y", visible=False)
        save(fig, "10_builtin_feature_importance")


    # 5. SHAP beeswarm: which features push the predicted price up (right) or down (left)

    def shap_beeswarm(pipeline, n_sample, title, filename, csv_name=None):
        """Explain a sample of test cars with SHAP and save the beeswarm plot."""
        prep, inner_model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
        X_sample = X_test.sample(n=min(n_sample, len(X_test)), random_state=42)
        X_enc = pd.DataFrame(prep.transform(X_sample),                   # the numbers the model actually sees
                             columns=[n.split("__", 1)[-1] for n in prep.get_feature_names_out()])
        values = shap.TreeExplainer(inner_model)(X_enc)                  # effect of each feature on each prediction
        shap.plots.beeswarm(values, max_display=20, show=False)
        plt.title(title, loc="left")
        plt.xlabel("SHAP value (effect on predicted log price)")
        plt.tight_layout()
        plt.savefig(f"{OUT}/{filename}.png", dpi=150)
        plt.close()
        print("saved", f"{OUT}/{filename}.png")
        if csv_name:                                                     # mean |SHAP| per feature
            mean_abs = pd.Series(np.abs(values.values).mean(axis=0), index=X_enc.columns).sort_values(ascending=False)
            mean_abs.to_csv(f"{RESULT_DIR}/{csv_name}.csv")


    # 6. XGBoost, the final model
    shap_beeswarm(joblib.load(f"{MODEL_DIR}/xgb_best.joblib"), N_SAMPLE_XGB,
                  "XGBoost - SHAP values (test set sample)", "11_shap_beeswarm", "shap_mean_abs")

    # 7. Random Forest, to check the patterns are not specific to one model
    shap_beeswarm(joblib.load(f"{MODEL_DIR}/rf_best.joblib"), N_SAMPLE_RF,
                  "Random Forest - SHAP values (test set sample)", "12_shap_beeswarm_rf")

    print(f"\nDone - all figures are in {OUT}/")


# ============================================================================
# PART 4 - Classification: training and evaluation (target: body_style)
# Random Forest and HistGradientBoosting, tuned with stratified 5-fold CV on macro F1.
# Every run saves its model, tuning table, test predictions and metrics under a unique name.
# ============================================================================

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

    return output_prefix   # name of this run, used by the result/figure functions


# ============================================================================
# PART 5 - Classification: per-class results, confusion matrix, feature importance
# Made from the files saved by run_categorization_v2(). With several runs of the same
# model, the run with the best CV macro F1 is shown.
# ============================================================================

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


# ============================================================================
# PART 6 - Classification: hyperparameter tuning figures
# Top-20 configurations and the CV score spread, from the saved tuning tables.
# ============================================================================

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


# ============================================================================
# MAIN - runs the parts selected in RUN
# ============================================================================

if __name__ == "__main__":
    if RUN["exploration"]:
        run_exploration()

    if RUN["unsupervised"]:
        run_unsupervised()

    if RUN["regression"]:
        run_regression()

    if RUN["regression_plots"]:
        make_regression_plots()

    if RUN["classification"]:
        # Random Forest: the full grid (3 x 4 x 4 x 4 = 192 combinations)
        rf_run = run_categorization_v2(MODEL_TYPE="random_forest", CUSTOM_PARAMS=True, CUSTOM_PARAM_DISTRIBUTIONS={
            "random_forest": {
                "model__n_estimators": [100, 200, 400],
                "model__max_depth": [10, 20, 30, None],
                "model__min_samples_leaf": [1, 2, 5, 10],
                "model__max_features": [0.3, 0.5, 0.8, "sqrt"],
            }
        })
        CLASSIFICATION_RF_RUNS = [rf_run]

        # HistGradientBoosting: the full grid (3^5 = 243 combinations), run in three
        # parts of 81, one per value of max_iter, as was done for the report
        CLASSIFICATION_HGB_RUNS = []
        for max_iter in [100, 200, 300]:
            CLASSIFICATION_HGB_RUNS.append(run_categorization_v2(
                MODEL_TYPE="hist_gradient_boosting", CUSTOM_PARAMS=True, CUSTOM_PARAM_DISTRIBUTIONS={
                    "hist_gradient_boosting": {
                        "model__max_iter": [max_iter],
                        "model__learning_rate": [0.03, 0.06, 0.1],
                        "model__max_leaf_nodes": [15, 31, 63],
                        "model__min_samples_leaf": [20, 50, 100],
                        "model__l2_regularization": [0.0, 1.0, 10.0],
                    }
                }))

    if RUN["classification_results"]:
        show_results(
            CLASSIFICATION_RF_RUNS,
            target="body_style",
            plot_confusion_matrix=True,
            show_feature_importance=True,
        )
        show_results(
            CLASSIFICATION_HGB_RUNS,
            target="body_style",
            plot_confusion_matrix=True,
            show_feature_importance=True,
        )

    if RUN["classification_tuning_plots"]:
        show_hyperparameter_plots(
            [f"{run}_tuning.csv" for run in CLASSIFICATION_HGB_RUNS],
            [f"{run}_tuning.csv" for run in CLASSIFICATION_RF_RUNS],
        )