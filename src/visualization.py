"""
Visualization for AIDev PR Dataset
- Boxplots: time-to-merge, review latency, comment/iteration counts
- Barplots: acceptance rates, reviewer types
- Pie charts: PR distribution
"""

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

PROCESSED_DIR = "data/processed"
OUTPUT_DIR = "outputs/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_parquet(os.path.join(PROCESSED_DIR, "final_analysis_table.parquet"))

sns.set(style="whitegrid", palette="pastel")

# ----------------------------
# 1. Boxplots for times and review depth
# ----------------------------
metrics = {
    "time_to_merge_hours": "Time to Merge (hours)",
    "review_latency_hours": "Review Latency (hours)",
    "comment_count": "Number of Comments",
    "iteration_count": "Iteration Count",
}

for col, label in metrics.items():
    if col in df.columns:
        df_plot = df[["pr_type", col]].dropna()  # enlever les lignes avec NaN
        if not df_plot.empty:
            plt.figure(figsize=(8, 6))
            sns.boxplot(x="pr_type", y=col, data=df_plot, showfliers=False)
            sns.stripplot(
                x="pr_type", y=col, data=df_plot, color="gray", alpha=0.3, jitter=0.2
            )
            plt.title(f"{label}: Agentic vs Human PRs")
            plt.ylabel(label)
            plt.xlabel("PR Type")
            plt.savefig(os.path.join(OUTPUT_DIR, f"{col}_boxplot.png"))
            plt.clf()
        else:
            print(f"Skipping {col}: no valid data available")
    else:
        print(f"Column {col} not found in dataframe")

# ----------------------------
# 2. Acceptance rate barplot
# ----------------------------
if "state" in df.columns:
    acceptance = df.groupby(["pr_type", "state"]).size().reset_index(name="count")
    if not acceptance.empty:
        plt.figure(figsize=(8, 6))
        sns.barplot(x="pr_type", y="count", hue="state", data=acceptance)
        plt.title("PR Acceptance Rate: Agentic vs Human")
        plt.ylabel("Number of PRs")
        plt.xlabel("PR Type")
        plt.savefig(os.path.join(OUTPUT_DIR, "acceptance_rate.png"))
        plt.clf()

# ----------------------------
# 3. Reviewer type distribution
# ----------------------------
if "pr_reviewer_type" in df.columns:
    reviewer_dist = (
        df.groupby("pr_type")["pr_reviewer_type"]
        .value_counts(normalize=True)
        .mul(100)
        .reset_index(name="percentage")
    )
    for pr_type in df["pr_type"].unique():
        subset = reviewer_dist[reviewer_dist["pr_type"] == pr_type]
        if not subset.empty:
            plt.figure(figsize=(6, 6))
            plt.pie(
                subset["percentage"],
                labels=subset["pr_reviewer_type"],
                autopct="%1.1f%%",
                startangle=140,
                colors=sns.color_palette("pastel"),
            )
            plt.title(f"Reviewer Type Distribution for {pr_type} PRs")
            plt.savefig(os.path.join(OUTPUT_DIR, f"{pr_type}_reviewer_pie.png"))
            plt.clf()

# ----------------------------
# 4. PR distribution pie chart
# ----------------------------
if "pr_type" in df.columns:
    pr_counts = df["pr_type"].value_counts()
    if not pr_counts.empty:
        plt.figure(figsize=(6, 6))
        plt.pie(
            pr_counts,
            labels=pr_counts.index,
            autopct="%1.1f%%",
            startangle=140,
            colors=sns.color_palette("pastel"),
        )
        plt.title("Agentic vs Human PR Distribution")
        plt.savefig(os.path.join(OUTPUT_DIR, "pr_type_distribution.png"))
        plt.clf()

print(f"All figures saved in `{OUTPUT_DIR}/`")
