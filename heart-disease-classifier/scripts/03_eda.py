"""
Task 1c: Exploratory Data Analysis
====================================
Generates professional EDA visualizations for the cleaned Heart Disease
dataset: feature distributions, class balance, correlation heatmap,
and target-wise comparisons.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
plt.rcParams["figure.dpi"] = 120

NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

FEATURE_LABELS = {
    "age": "Age (years)", "sex": "Sex (1=M, 0=F)", "cp": "Chest Pain Type",
    "trestbps": "Resting BP (mm Hg)", "chol": "Cholesterol (mg/dl)",
    "fbs": "Fasting Blood Sugar >120", "restecg": "Resting ECG",
    "thalach": "Max Heart Rate", "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression (oldpeak)", "slope": "ST Slope",
    "ca": "Major Vessels (0-3)", "thal": "Thalassemia", "target": "Heart Disease"
}


def plot_class_balance(df, out_name="01_class_balance.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    counts = df["target"].value_counts().sort_index()
    labels = ["No Disease (0)", "Disease Present (1)"]
    colors = ["#4C72B0", "#C44E52"]

    axes[0].bar(labels, counts.values, color=colors, edgecolor="black", linewidth=0.6)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 5, f"{v} ({v/len(df)*100:.1f}%)", ha="center", fontweight="bold")
    axes[0].set_title("Class Balance: Target Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Patients")
    axes[0].set_ylim(0, max(counts.values) * 1.2)

    axes[1].pie(counts.values, labels=labels, autopct="%1.1f%%", colors=colors,
                startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    axes[1].set_title("Class Proportion", fontweight="bold")

    plt.suptitle("Heart Disease Target Class Balance", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close()
    print(f"Saved {out_name}")


def plot_numeric_histograms(df, out_name="02_numeric_histograms.png"):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, col in enumerate(NUMERIC_COLS):
        sns.histplot(data=df, x=col, hue="target", kde=True, ax=axes[i],
                     palette=["#4C72B0", "#C44E52"], alpha=0.6, bins=20,
                     legend=(i == 0))
        axes[i].set_title(FEATURE_LABELS[col], fontweight="bold")
        axes[i].set_xlabel("")

    axes[-1].axis("off")
    if axes[0].get_legend():
        axes[0].get_legend().set_title("Target")

    plt.suptitle("Distribution of Numeric Features by Heart Disease Status",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close()
    print(f"Saved {out_name}")


def plot_categorical_countplots(df, out_name="03_categorical_distributions.png"):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.flatten()

    for i, col in enumerate(CATEGORICAL_COLS):
        sns.countplot(data=df, x=col, hue="target", ax=axes[i],
                       palette=["#4C72B0", "#C44E52"], legend=(i == 0))
        axes[i].set_title(FEATURE_LABELS[col], fontweight="bold")
        axes[i].set_xlabel("")
        axes[i].set_ylabel("Count" if i % 4 == 0 else "")

    if axes[0].get_legend():
        axes[0].get_legend().set_title("Target")

    plt.suptitle("Categorical Feature Distributions by Heart Disease Status",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close()
    print(f"Saved {out_name}")


def plot_correlation_heatmap(df, out_name="04_correlation_heatmap.png"):
    corr = df.drop(columns=["source"], errors="ignore").corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 8}, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close()
    print(f"Saved {out_name}")


def plot_boxplots(df, out_name="05_boxplots_by_target.png"):
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.5))

    for i, col in enumerate(NUMERIC_COLS):
        sns.boxplot(data=df, x="target", y=col, ax=axes[i],
                    palette=["#4C72B0", "#C44E52"], hue="target", legend=False)
        axes[i].set_title(FEATURE_LABELS[col], fontweight="bold")
        axes[i].set_xlabel("Heart Disease")
        axes[i].set_xticks([0, 1])
        axes[i].set_xticklabels(["No", "Yes"])

    plt.suptitle("Numeric Feature Spread by Heart Disease Status (Outlier Check)",
                 fontsize=14, fontweight="bold", y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close()
    print(f"Saved {out_name}")


def plot_age_sex_risk(df, out_name="06_age_sex_risk.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    age_bins = pd.cut(df["age"], bins=[28, 40, 50, 60, 70, 80],
                       labels=["29-40", "41-50", "51-60", "61-70", "71-80"])
    age_risk = df.groupby(age_bins, observed=True)["target"].mean() * 100
    axes[0].bar(age_risk.index.astype(str), age_risk.values, color="#55A868", edgecolor="black")
    axes[0].set_title("Heart Disease Prevalence by Age Group", fontweight="bold")
    axes[0].set_ylabel("% with Heart Disease")
    axes[0].set_xlabel("Age Group")
    for i, v in enumerate(age_risk.values):
        axes[0].text(i, v + 1, f"{v:.0f}%", ha="center", fontweight="bold")

    sex_risk = df.groupby("sex")["target"].mean() * 100
    sex_labels = ["Female", "Male"]
    axes[1].bar(sex_labels, sex_risk.values, color=["#DD8452", "#4C72B0"], edgecolor="black")
    axes[1].set_title("Heart Disease Prevalence by Sex", fontweight="bold")
    axes[1].set_ylabel("% with Heart Disease")
    for i, v in enumerate(sex_risk.values):
        axes[1].text(i, v + 1, f"{v:.0f}%", ha="center", fontweight="bold")

    plt.suptitle("Demographic Risk Patterns", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close()
    print(f"Saved {out_name}")


def print_summary_stats(df):
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nTarget distribution:\n{df['target'].value_counts()}")
    print(f"\nDescriptive statistics (numeric features):")
    print(df[NUMERIC_COLS].describe().round(2))
    print(f"\nMissing values: {df.isna().sum().sum()}")


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "heart_disease_clean.csv"))

    print_summary_stats(df)
    plot_class_balance(df)
    plot_numeric_histograms(df)
    plot_categorical_countplots(df)
    plot_correlation_heatmap(df)
    plot_boxplots(df)
    plot_age_sex_risk(df)

    print("\nAll EDA visualizations saved to:", FIG_DIR)
