"""
step 5: Compare model predictions against my labeled sample.
Computes accuracy, confusion matrix, precision/recall per class.
Also prints example mistakes so I can discuss them in the write up.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

PREDICTIONS_PATH = "data/nvidia_predictions.csv"
LABELS_PATH = "data/labeling_sample.csv"

## loading both files 
preds = pd.read_csv(PREDICTIONS_PATH)
labels = pd.read_csv(LABELS_PATH)
print(f"Predictions: {len(preds):,} rows")
print(f"Hand labels: {len(labels):,} rows")

## fixing the label text so comparison is case-insensitive
preds["predicted_label"] = preds["predicted_label"].str.lower().str.strip()
labels["my_label"] = labels["my_label"].str.lower().str.strip()

## Merge the two files on headline 
merged = labels.merge(
    preds[["headline", "predicted_label", "confidence"]],
    on="headline",
    how="left",
)
print(f"\nAfter merge: {len(merged):,} rows")

## this is like safety net drop rows where hand label is missing or invalid
## i have only made 100 pabels for 2988 headlines but if i want to scale it then the samle size can be bigger and then this block would be necessary 
valid_labels = {"positive", "negative", "neutral"}
before = len(merged)
merged = merged[merged["my_label"].isin(valid_labels)]
after = len(merged)
print(f"Dropped {before - after} rows with missing/invalid hand labels")
print(f"Usable comparison rows: {after}")


## these are the compariso variables 
## using y_true and y_pred as universal names for machine learning
y_true = merged["my_label"]
y_pred = merged["predicted_label"]

## headline accuracy 
acc = accuracy_score(y_true, y_pred)
print(f"\n /\/\/\/\ RESULTS /\/\/\/\ ")
print(f"Accuracy: {acc:.1%}")

## per-class precision / recall / F1 
print(f"\nClassification report:")
print(classification_report(y_true, y_pred, digits=3))

## i'm going for Confusion matrix 
classes = ["positive", "negative", "neutral"]
cm = confusion_matrix(y_true, y_pred, labels=classes)
cm_df = pd.DataFrame(cm, index=[f"true_{c}" for c in classes],
                         columns=[f"pred_{c}" for c in classes])
print(f"\nConfusion matrix (rows = your label, cols = model's prediction):")
print(cm_df)

## Example mistakes to discuss in the PDF 
mistakes = merged[merged["my_label"] != merged["predicted_label"]]
print(f"\nTotal disagreements: {len(mistakes)} / {len(merged)}")

print(f"\n--- 10 example disagreements ---")
for _, row in mistakes.head(10).iterrows():
    print(f"  I: {row['my_label']:>8} | MODEL: {row['predicted_label']:>8} | "
          f"conf {row['confidence']:.2f} | {row['headline'][:120]}")

# save merged file as this will be in the PDF charts
merged.to_csv("data/validation_merged.csv", index=False)
print(f"\nSaved merged comparison to data/validation_merged.csv")