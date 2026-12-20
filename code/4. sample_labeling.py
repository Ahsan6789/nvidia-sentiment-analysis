"""
step 4a: Sample 100 random headlines for hand-labeling.
Creates a CSV with headline + empty my_label column.
I fill in pos/neg/neu in Excel or Google Sheets, then save.
"""

import pandas as pd
import numpy as np
from pathlib import Path

INPUT_PATH = "data/nvidia_predictions.csv"
OUTPUT_PATH = "data/labeling_sample.csv"
N_SAMPLES = 100
SEED = 42

## loading the predictions 
df = pd.read_csv(INPUT_PATH)
print(f"Total headlines: {len(df):,}")

## sampling 100 random headlines 
## using a fixed seed so i can reproduce the sample
sample = df.sample(n=N_SAMPLES, random_state=SEED).copy()

## this will hide the model's prediction while labeling 
## i havent actually seen the model's answer while labeling.
## as that hat would bias the labels and inflate the accuracy.

sample = sample[["headline", "date"]].reset_index(drop=True)
sample["my_label"] = "" 


Path("data").mkdir(exist_ok=True)
sample.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved {N_SAMPLES} headlines to {OUTPUT_PATH}")
print("\nNext step:")
print(f"  1. Open {OUTPUT_PATH} in Excel.")
print(f"  2. Fill the 'my_label' column with: positive, negative, or neutral.")
print(f"  3. Save as CSV when done.")