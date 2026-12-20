
"""
Step 1 of the exam pipeline
Downloads the SP500 financial news dataset from Hugging Face,
filters to only NVIDIA (NVDA) articles, saves a clean CSV
"""

import pandas as pd
from huggingface_hub import hf_hub_download

## Downloading the dataset
print("Downloading the dataset from Hugging Face... (first time only)")

## this is where the actual downlaod is happening, it runs first time and caches the file locally for future use
file_path = hf_hub_download(
    repo_id="KrossKinetic/SP500-Financial-News-Articles-Time-Series",
    filename="stock_data_articles.jsonl",
    repo_type="dataset"
)

print(f"Saved to: {file_path}")

## Loading into pandas 
print("Loading into pandas...")
df = pd.read_json(file_path, lines=True)

print(f"Total articles in dataset: {len(df):,}")
print(f"Columns: {df.columns.tolist()}")

## Filter to only NVIDIA data as that is the company i'e decided to do the project on 
nvda = df[df["symbol"] == "NVDA"].copy()
print(f"\nNVIDIA articles: {len(nvda):,}")

## Going to do some small clean up: parse dates, drop stubs
nvda["date"] = pd.to_datetime(nvda["Publishdate"])
nvda["word_count"] = nvda["Text"].str.split().str.len()

## i'm going to drop articles that are less then 50 words basically short articles that are not useful for analysis
nvda = nvda[nvda["word_count"] >= 50]  
print(f"After dropping stubs (<50 words): {len(nvda):,}")

## Here i'm only keeping the columns I need
nvda = nvda[["date", "symbol", "Title", "Text", "links"]].sort_values("date")
nvda = nvda.reset_index(drop=True)

## Save 
out_path = "data/nvidia_news.csv"

## trying to be a bit smart here, by not adding an extra index column to the csv file or 
## else it be like an extra column with 0,1,2
nvda.to_csv(out_path, index=False)

print(f"\nSaved {len(nvda):,} NVIDIA articles to {out_path}")
print(f"Date range: {nvda['date'].min().date()} to {nvda['date'].max().date()}")

## Peek at a few 
print("\nFirst 3 headlines:")
for i, row in nvda.head(3).iterrows():
    print(f"  [{row['date'].date()}] {row['Title']}")