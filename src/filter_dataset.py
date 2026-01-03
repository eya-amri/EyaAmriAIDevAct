"""
Filter the AIDev curated subset:
- repositories with more than 100 stars
- label PRs as Agentic or Human
"""

import pandas as pd
import os

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)

# Load tables
pr = pd.read_parquet(os.path.join(RAW_DIR, "all_pull_request.parquet"))
repo = pd.read_parquet(os.path.join(RAW_DIR, "all_repository.parquet"))

# Filter repositories with >100 stars
popular_repos = repo[repo["stars"] > 100]
pr_curated = pr[pr["repo_id"].isin(popular_repos["id"])]

# Label PR type
pr_curated["pr_type"] = pr_curated["agent"].apply(lambda x: "Agentic" if x else "Human")

# Save curated subset
pr_curated.to_parquet(os.path.join(PROCESSED_DIR, "pull_requests_filtered.parquet"))
popular_repos.to_parquet(os.path.join(PROCESSED_DIR, "repositories_filtered.parquet"))

print("Curated PRs:", len(pr_curated))
print("Curated Repositories:", len(popular_repos))
print("Filtered datasets saved to `data/processed/` successfully!")
