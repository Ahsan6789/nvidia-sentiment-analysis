"""
Step 1: Load Kaggle news dataset, filter to NVIDIA, save clean CSV.
Dataset: miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests
Source file: data/raw_analyst_ratings.csv
"""

import pandas as pd
from pathlib import Path

INPUT_PATH = "data/raw_analyst_ratings.csv"
OUTPUT_PATH = "data/nvidia_news.csv"
## i can change the ticker here if i want to look into different companies
TICKER = "NVDA"

print(f"Loading {INPUT_PATH}... (this may take 20-30 seconds for 1M+ rows)")
## using low_memory=false to load the whole file at once
df = pd.read_csv( INPUT_PATH,low_memory=False,)


print(f"Columns: {df.columns.tolist()}")
print(f"Total headlines in dataset: {len(df):,}")
print(f"Unique tickers: {df['stock'].nunique():,}")

## this didnt work i got an error form this as the adte column was different then i thought 
## print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")

## this is i add later as to see why i got the error form the date column 
## and it looks more like timestamp as in dates + timezone together 
print(f"\nSample raw date values:")
print(df["date"].dropna().astype(str).head(5).tolist())



## here i'm trying to be a bit careful here onlt taking first 10 characters from the date column values 
df["date"] = pd.to_datetime(df["date"].astype(str).str[:10], errors="coerce")

## and to have clean column drop any of the rows wiith NAT (not-a-time)
df = df.dropna(subset=["date"])


print(f"\nAfter date parse: {len(df):,} rows kept")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")


## Now i can filter to NVIDIA 
nvda = df[df["stock"] == TICKER].copy()
print(f"\n{TICKER} headlines: {len(nvda):,}")


## if i did any mistake to get the actual nvidia ticker thiswill get me the top 20 tickers
if len(nvda) == 0:
    print("No rows for NVDA. Check the 'stock' column values below:")
    print(df["stock"].value_counts().head(20))
    raise SystemExit

## sorting the filterd values by date
nvda = nvda.sort_values("date").reset_index(drop=True)

## i originally didnt wanted to do this as the the earlier headline number was good for me 
nvda = nvda.drop_duplicates(subset=["headline"])  

## Keep only the columns needed
keep_cols = [c for c in ["headline", "date", "stock", "publisher", "url"] if c in nvda.columns]
nvda = nvda[keep_cols]

## Saving the data to the file path
Path("data").mkdir(exist_ok=True)
nvda.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved {len(nvda):,} unique {TICKER} headlines to {OUTPUT_PATH}")
print(f"Date range: {nvda['date'].min().date()} to {nvda['date'].max().date()}")

## looking at how the data looks like finally 
print("\nFirst 5 headlines:")
for _, row in nvda.head(5).iterrows():
    print(f"  [{row['date'].date()}] {row['headline'][:90]}")

## Headlines per year and i also do a sortting by year 
print("\nHeadlines per year:")
print(nvda["date"].dt.year.value_counts().sort_index())