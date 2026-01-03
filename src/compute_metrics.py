"""
Compute all metrics required to answer the research questions:
RQ1: Review turnaround time
RQ2: Review depth
RQ3: Acceptance rate & reviewer type
"""

import pandas as pd
import os

PROCESSED_DIR = "data/processed"
RAW_DIR = "data/raw"

# ---------------------------
# 1. Load curated subset tables
# ---------------------------
pr = pd.read_parquet(os.path.join(PROCESSED_DIR, "pull_requests_filtered.parquet"))
reviews = pd.read_parquet(os.path.join(RAW_DIR, "pr_reviews.parquet"))
comments = pd.read_parquet(os.path.join(RAW_DIR, "pr_comments.parquet"))
review_comments = pd.read_parquet(os.path.join(RAW_DIR, "pr_review_comments.parquet"))
commits = pd.read_parquet(os.path.join(RAW_DIR, "pr_commits.parquet"))

# ---------------------------
# 2. Compute time metrics (RQ1)
# ---------------------------
pr["created_at"] = pd.to_datetime(pr["created_at"])
pr["merged_at"] = pd.to_datetime(pr["merged_at"])
pr["closed_at"] = pd.to_datetime(pr["closed_at"])

# Time to merge / close
pr["time_to_merge_hours"] = (
    pr["merged_at"] - pr["created_at"]
).dt.total_seconds() / 3600
pr["time_to_close_hours"] = (
    pr["closed_at"] - pr["created_at"]
).dt.total_seconds() / 3600

# Review latency: time until first review or comment
reviews["submitted_at"] = pd.to_datetime(reviews["submitted_at"])
comments["created_at"] = pd.to_datetime(comments["created_at"])

first_review = reviews.groupby("pr_id")["submitted_at"].min()
first_comment = comments.groupby("pr_id")["created_at"].min()

# Combine first review and comment safely, ignoring NaT
first_interaction = pd.concat([first_review, first_comment], axis=1).min(
    axis=1, skipna=True
)
pr["review_latency_hours"] = (
    first_interaction - pr["created_at"]
).dt.total_seconds() / 3600

# ---------------------------
# 3. Compute review depth (RQ2)
# ---------------------------
comment_counts = comments.groupby("pr_id").size()
review_comment_counts = review_comments.groupby("pull_request_review_id").size()
# Map review_comment_counts to PR ID
review_comment_counts.index = reviews.loc[
    reviews["id"].isin(review_comment_counts.index), "pr_id"
]
pr["comment_count"] = comment_counts.add(
    review_comment_counts.groupby(level=0).sum(), fill_value=0
)

# Iteration count: number of commits per PR
pr["iteration_count"] = commits.groupby("pr_id").size()
pr["iteration_count"] = pr["iteration_count"].fillna(0)

# Review verdict distribution
review_verdicts = reviews.groupby("pr_id")["state"].value_counts().unstack(fill_value=0)
pr["changes_requested_count"] = review_verdicts.get("CHANGES_REQUESTED", 0)
pr["approved_count"] = review_verdicts.get("APPROVED", 0)
pr["total_reviews"] = pr["changes_requested_count"] + pr["approved_count"]
pr["pct_changes_requested"] = pr["changes_requested_count"] / pr[
    "total_reviews"
].replace(0, 1)
pr["pct_approved"] = pr["approved_count"] / pr["total_reviews"].replace(0, 1)

# ---------------------------
# 4. Classify reviewer type & compute merge rate (RQ3)
# ---------------------------
# Reviewer type: Bot or Human
if "user_type" in reviews.columns:
    reviews["reviewer_type"] = reviews["user_type"]
else:
    reviews["reviewer_type"] = reviews["user"].apply(
        lambda x: "Bot" if str(x).lower().endswith("bot") else "Human"
    )

# Identify reviewer type per PR: Bot, Human, or Hybrid
reviewer_types_per_pr = reviews.groupby("pr_id")["reviewer_type"].unique().reset_index()


def classify_pr(types):
    if len(types) == 1:
        return types[0]
    else:
        return "Hybrid"


reviewer_types_per_pr["pr_reviewer_type"] = reviewer_types_per_pr[
    "reviewer_type"
].apply(classify_pr)

## PR merge info
pr_merge_info = pd.merge(
    reviewer_types_per_pr,
    pr[["id", "merged_at"]],
    left_on="pr_id",
    right_on="id",
    how="left",
)

# PR mergée si merged_at non null
pr_merge_info["is_merged"] = pr_merge_info["merged_at"].notna()

# Merge rate par type de reviewer
merge_rate = pr_merge_info.groupby("pr_reviewer_type")["is_merged"].mean()

print("Merge rate by reviewer type:")
print(merge_rate)

# ---------------------------
# 5. Save analysis-ready table
# ---------------------------
os.makedirs(PROCESSED_DIR, exist_ok=True)
pr.to_parquet(os.path.join(PROCESSED_DIR, "final_analysis_table.parquet"), index=False)
print("Metrics computed and saved to final_analysis_table.parquet")
print("Computation of all metrics completed successfully!")
