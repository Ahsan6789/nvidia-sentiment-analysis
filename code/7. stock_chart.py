"""
Step 7: Downloading NVIDIA stock prices, aggregate sentiment to weekly level,
and build the charts for the writeup:
  - Chart 1: NVIDIA price + FinBERT sentiment, two panels, same time axis
  - Chart 2: Weekly sentiment vs weekly abnormal return (scatter)
  - Reports Spearman correlation.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr

FINBERT_PATH = "data/nvidia_finbert.csv"
OUTPUT_DIR = Path("figures")
TICKER = "NVDA"

# 1.Load FinBERT predictions 
df = pd.read_csv(FINBERT_PATH)
df["date"] = pd.to_datetime(df["date"])
print(f"Loaded {len(df):,} headlines with FinBERT labels")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")

# 2.Turn categorical labels into numeric score
label_to_score = {"positive": 1, "neutral": 0, "negative": -1}
df["sentiment_score"] = df["finbert_label"].map(label_to_score)

# 3.Aggregate to daily, then weekly average 
daily = df.groupby("date")["sentiment_score"].mean()
weekly_sentiment = daily.resample("W").mean()
weekly_count = df.groupby("date").size().resample("W").sum()
print(f"\nWeeks with news coverage: {weekly_sentiment.notna().sum()}")

# 4.Download NVIDIA + SPY (market benchmark) prices 
start = (df["date"].min() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
end   = (df["date"].max() + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
print(f"\nDownloading prices from {start} to {end}...")
prices = yf.download([TICKER, "SPY"], start=start, end=end,
                     auto_adjust=True, progress=False)["Close"]
print(f"Price rows: {len(prices)}")

# 5.Weekly closing prices and weekly returns
weekly_price = prices.resample("W").last()
weekly_return = np.log(weekly_price).diff()
weekly_abn_return = weekly_return[TICKER] - weekly_return["SPY"]

# 6.Align sentiment and returns on the same weekly index 
analysis = pd.DataFrame({
    "sentiment": weekly_sentiment,
    "n_articles": weekly_count,
    "nvda_return": weekly_return[TICKER],
    "abn_return": weekly_abn_return,
    "nvda_price": weekly_price[TICKER],
}).dropna(subset=["sentiment", "abn_return"])
print(f"\nWeeks in analysis after alignment: {len(analysis)}")

# 7. Correlation between sentiment and next-week abnormal return ----
# Use NEXT week's return so we're not just measuring same-day reaction
analysis["next_week_abn_return"] = analysis["abn_return"].shift(-1)
same_week = spearmanr(analysis["sentiment"], analysis["abn_return"], nan_policy="omit")
next_week = spearmanr(analysis["sentiment"].iloc[:-1], analysis["next_week_abn_return"].iloc[:-1], nan_policy="omit")
print(f"\nSpearman correlation (same-week):  rho = {same_week.statistic:+.3f}, p = {same_week.pvalue:.3f}")
print(f"Spearman correlation (next-week):  rho = {next_week.statistic:+.3f}, p = {next_week.pvalue:.3f}")

#. Chart 1: NVDA price + weekly sentiment, two panels 
OUTPUT_DIR.mkdir(exist_ok=True)
fig, (ax_price, ax_sent) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

ax_price.plot(analysis.index, analysis["nvda_price"], color="#1f77b4", lw=1.5)
ax_price.set_ylabel("NVDA closing price (USD)")
ax_price.set_title("NVIDIA stock price and news sentiment, 2011–2020")
ax_price.grid(True, alpha=0.3)

# Rolling 4-week mean on sentiment to smooth short-term noise
sent_smoothed = analysis["sentiment"].rolling(4, min_periods=1).mean()
ax_sent.plot(analysis.index, sent_smoothed, color="#d62728", lw=1.5, label="4-week MA")
ax_sent.axhline(0, color="grey", lw=0.8, ls="--")
ax_sent.set_ylabel("Mean sentiment\n(-1 negative, +1 positive)")
ax_sent.set_xlabel("Date")
ax_sent.grid(True, alpha=0.3)
ax_sent.legend(loc="upper left", fontsize=9)

fig.tight_layout()
chart1_path = OUTPUT_DIR / "price_vs_sentiment.png"
fig.savefig(chart1_path, dpi=150)
print(f"\nSaved chart to {chart1_path}")

# Chart 2: Scatter of weekly sentiment vs same-week abnormal return 
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(analysis["sentiment"], 100 * analysis["abn_return"],
           alpha=0.4, s=20, color="#2ca02c")
ax.axhline(0, color="grey", lw=0.8)
ax.axvline(0, color="grey", lw=0.8)
ax.set_xlabel("Weekly sentiment score")
ax.set_ylabel("Weekly abnormal return (%)")
ax.set_title(f"Sentiment vs abnormal return (Spearman ρ = {same_week.statistic:+.2f})")
ax.grid(True, alpha=0.3)
fig.tight_layout()
chart2_path = OUTPUT_DIR / "sentiment_vs_return.png"
fig.savefig(chart2_path, dpi=150)
print(f"Saved chart to {chart2_path}")

# Save the analysis dataframe for the write up 
analysis.to_csv("data/weekly_analysis.csv")
print(f"\nSaved weekly analysis to data/weekly_analysis.csv")
print(f"\nTop 5 highest-sentiment weeks:")
print(analysis.nlargest(5, "sentiment")[["sentiment", "n_articles", "abn_return"]].round(3))
print(f"\nTop 5 lowest-sentiment weeks:")
print(analysis.nsmallest(5, "sentiment")[["sentiment", "n_articles", "abn_return"]].round(3))