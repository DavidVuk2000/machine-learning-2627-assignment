# File for visualizing the cleaning process of the data and the data exploration using figures and printing the information

import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_predict, train_test_split, cross_validate, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import TargetEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import TargetEncoder
from xgboost import XGBRegressor
import math
import time
warnings.filterwarnings("ignore")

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