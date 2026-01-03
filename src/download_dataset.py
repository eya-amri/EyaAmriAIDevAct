import os
import pandas as pd

RAW_DIR = "data/raw"
os.makedirs(RAW_DIR, exist_ok=True)

TABLES = [
    "all_pull_request",
    "all_repository",
    "all_user",
    "pr_reviews",
    "pr_comments",
    "pr_review_comments",
    "pr_commits",
]

BASE_URL = "https://huggingface.co/datasets/hao-li/AIDev/resolve/main/"

# Download each table
for table in TABLES:
    output_file = os.path.join(RAW_DIR, f"{table}.parquet")
    if not os.path.exists(output_file):
        print(f"Downloading {table}...")
        df = pd.read_parquet(BASE_URL + table + ".parquet")
        df.to_parquet(output_file)
    else:
        print(f"{table} already exists. Skipping download.")

print("\nAll tables downloaded to `data/raw/` successfully!")
