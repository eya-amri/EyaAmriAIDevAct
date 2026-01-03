"""
Comprehensive Statistics & Tests – AIDev PR Dataset
Includes descriptive statistics and hypothesis tests (RQ1-RQ3)
"""

import os
import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency

# ----------------------------
# Paths
# ----------------------------
PROCESSED_DIR = "data/processed"
RAW_DIR = "data/raw"
OUTPUT_DIR = "outputs/statistics_summary"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------
# 1. Load data
# ----------------------------
df = pd.read_parquet(os.path.join(PROCESSED_DIR, "final_analysis_table.parquet"))
reviews = pd.read_parquet(os.path.join(RAW_DIR, "pr_reviews.parquet"))

# ----------------------------
# 2. Reviewer type classification
# ----------------------------
reviews["reviewer_type"] = reviews["user"].apply(
    lambda x: "Bot" if str(x).endswith("[bot]") else "Human"
)

pr_reviewers = reviews.groupby("pr_id")["reviewer_type"].unique().reset_index()


def classify_reviewers(types):
    types_set = set(types)
    if {"Human", "Bot"} <= types_set:
        return "Hybrid"
    elif "Human" in types_set:
        return "Human"
    elif "Bot" in types_set:
        return "Bot"
    else:
        return "Unknown"


pr_reviewers["pr_reviewer_type"] = pr_reviewers["reviewer_type"].apply(
    classify_reviewers
)

# Merge reviewer info into main df
df = df.merge(
    pr_reviewers[["pr_id", "pr_reviewer_type"]],
    left_on="id",
    right_on="pr_id",
    how="left",
)

# ----------------------------
# 3. Separate Agentic vs Human PRs
# ----------------------------
agentic = df[df["pr_type"] == "Agentic"]
human = df[df["pr_type"] == "Human"]

# ----------------------------
# 4. Basic descriptive statistics
# ----------------------------
total_prs = len(df)
agentic_prs = len(agentic)
human_prs = len(human)
merged_prs = df["merged_at"].notna().sum()
closed_prs = df["closed_at"].notna().sum()

print(f"Total PRs: {total_prs}")
print(f"Agentic PRs: {agentic_prs} ({agentic_prs/total_prs*100:.2f}%)")
print(f"Human PRs: {human_prs} ({human_prs/total_prs*100:.2f}%)\n")
print(f"Merged PRs: {merged_prs} ({merged_prs/total_prs*100:.2f}%)")
print(f"Closed PRs: {closed_prs} ({closed_prs/total_prs*100:.2f}%)\n")

# Merge rate per PR type
merge_rate_type = df.groupby("pr_type")["merged_at"].apply(
    lambda x: x.notna().mean() * 100
)
print("Merge rate per PR type (%):")
print(merge_rate_type)
print()

# ----------------------------
# 5. Time metrics & review depth
# ----------------------------
time_cols = ["time_to_merge_hours", "time_to_close_hours", "review_latency_hours"]
review_cols = ["comment_count", "iteration_count"]


def print_stats(df_subset, label):
    print(f"--- {label} ---")
    for col in time_cols + review_cols:
        data = df_subset[col].dropna()
        if len(data) == 0:
            continue
        print(
            f"{col.replace('_',' ').title()}: mean={data.mean():.2f}, median={data.median():.2f}, max={data.max():.2f}, min={data.min():.2f}"
        )
    print()


print_stats(agentic, "Agentic PRs")
print_stats(human, "Human PRs")


# ----------------------------
# 6. Statistical tests
# ----------------------------
def safe_mannwhitneyu(x, y, label=""):
    x = x.dropna()
    y = y.dropna()
    if len(x) < 2 or len(y) < 2:
        print(f"{label} Mann-Whitney U: sample too small")
        return None, None
    u, p = mannwhitneyu(x, y)
    print(f"{label} Mann-Whitney U p-value: {p:.4f}")
    return u, p


print("\n=== RQ1: Turnaround Time ===")
safe_mannwhitneyu(
    agentic["time_to_merge_hours"], human["time_to_merge_hours"], "Time-to-merge"
)
safe_mannwhitneyu(
    agentic["time_to_close_hours"], human["time_to_close_hours"], "Time-to-close"
)
safe_mannwhitneyu(
    agentic["review_latency_hours"], human["review_latency_hours"], "Review latency"
)

print("\n=== RQ2: Review Depth ===")
safe_mannwhitneyu(agentic["comment_count"], human["comment_count"], "Comment count")
safe_mannwhitneyu(
    agentic["iteration_count"], human["iteration_count"], "Iteration count"
)

print("\n=== RQ3: Acceptance Rate & Reviewer Type ===")
# Acceptance rate Chi²
if "state" in df.columns:
    contingency = pd.crosstab(df["pr_type"], df["state"])
    if contingency.shape[0] > 1 and contingency.shape[1] > 1:
        chi2, p, _, _ = chi2_contingency(contingency)
        print(f"Acceptance rate Chi-square p-value: {p:.4f}")
    else:
        print("Acceptance rate Chi-square: not enough categories")
else:
    print("Column 'state' not found in dataframe")

# Reviewer type Chi²
if "pr_reviewer_type" in df.columns:
    contingency = pd.crosstab(df["pr_type"], df["pr_reviewer_type"])
    if contingency.shape[0] > 1 and contingency.shape[1] > 1:
        chi2, p, _, _ = chi2_contingency(contingency)
        print(f"Reviewer type Chi-square p-value: {p:.4f}")
    else:
        print("Reviewer type Chi-square: not enough categories")
else:
    print("Column 'pr_reviewer_type' not found in dataframe")

# ----------------------------
# 7. Save summary CSV
# ----------------------------
summary_table = []
for pr_type in ["Agentic", "Human"]:
    subset = df[df["pr_type"] == pr_type]
    merged_pct = subset["merged_at"].notna().mean() * 100
    closed_pct = subset["closed_at"].notna().mean() * 100
    row = {
        "PR Type": pr_type,
        "Total PRs": len(subset),
        "Merged %": round(merged_pct, 2),
        "Closed %": round(closed_pct, 2),
        "Avg Time-to-Merge": round(subset["time_to_merge_hours"].mean(), 2),
        "Median Time-to-Merge": round(subset["time_to_merge_hours"].median(), 2),
        "Avg Review Latency": round(subset["review_latency_hours"].mean(), 2),
        "Median Review Latency": round(subset["review_latency_hours"].median(), 2),
        "Avg Comment Count": round(subset["comment_count"].mean(), 2),
        "Median Comment Count": round(subset["comment_count"].median(), 2),
        "Avg Iteration Count": round(subset["iteration_count"].mean(), 2),
        "Median Iteration Count": round(subset["iteration_count"].median(), 2),
    }
    summary_table.append(row)

summary_df = pd.DataFrame(summary_table)
summary_df.to_csv(os.path.join(OUTPUT_DIR, "pr_statistics_summary.csv"), index=False)
print(f"\nSummary statistics saved to `{OUTPUT_DIR}/pr_statistics_summary.csv`")
print(summary_df)
