"""
Step 6a: Run FinBERT on all NVIDIA headlines and compare both models
(zero-shot MiniLM vs finance-tuned FinBERT) against hand labels.
Model page: https://huggingface.co/ProsusAI/finbert
"""

import numpy as np
import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

HEADLINES_PATH  = "data/nvidia_news.csv"
LABELS_PATH     = "data/labeling_sample.csv"
OUTPUT_PATH     = "data/nvidia_finbert.csv"
COMPARISON_PATH = "data/model_comparison.csv"
MODEL_NAME      = "ProsusAI/finbert"

## Loading the data
df = pd.read_csv(HEADLINES_PATH)
print(f"Loaded {len(df):,} headlines")

## loading the FinBERT model + tokenizer aim i to get better accuracy then the minilm
print(f"Loading {MODEL_NAME} (first run downloads ~440 MB)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()  # inference mode, no gradient tracking
print("Model loaded.")

## scoring every headline i have got so far 
headlines = df["headline"].astype(str).tolist()
batch_size = 32
all_predictions = []
all_confidences = []


## tokenization is happening in this block
print(f"\nScoring {len(headlines):,} headlines in batches of {batch_size}...")
for i in range(0, len(headlines), batch_size):
    batch = headlines[i : i + batch_size]
    inputs = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1).numpy()
    for p in probs:
        idx = int(np.argmax(p))
        all_predictions.append(model.config.id2label[idx].lower())
        all_confidences.append(float(p[idx]))
    if (i // batch_size) % 10 == 0:
        print(f"  Processed {i + batch_size:,} / {len(headlines):,}")

df["finbert_label"] = all_predictions
df["finbert_confidence"] = all_confidences

## save FinBERT predictions 
df.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved FinBERT predictions to {OUTPUT_PATH}")
print(f"\nFinBERT label distribution:")
print(df["finbert_label"].value_counts())

## Now i'm trying to compare both models sentence-transformer with FinBert to the labels i wrote
labels = pd.read_csv(LABELS_PATH)
labels["my_label"] = labels["my_label"].str.lower().str.strip()

## loading the zero-shot predictions too
zs = pd.read_csv("data/nvidia_predictions.csv")[["headline", "predicted_label"]]
zs.rename(columns={"predicted_label": "zeroshot_label"}, inplace=True)
zs["zeroshot_label"] = zs["zeroshot_label"].str.lower().str.strip()

# Merge: hand labels + zero-shot predictions + FinBERT predictions
comparison = labels.merge(zs, on="headline", how="left")
comparison = comparison.merge(
    df[["headline", "finbert_label", "finbert_confidence"]],
    on="headline", how="left",
)
comparison["finbert_label"] = comparison["finbert_label"].str.lower().str.strip()

comparison.to_csv(COMPARISON_PATH, index=False)
print(f"\nSaved model comparison to {COMPARISON_PATH}")

# i'm hoping to get better scores from finbert 
print("\n  ___MODEL COMPARISON___ ")
for model_col in ["zeroshot_label", "finbert_label"]:
    name = "Zero-shot MiniLM" if "zeroshot" in model_col else "FinBERT"
    acc = accuracy_score(comparison["my_label"], comparison[model_col])
    print(f"\n{name} — accuracy: {acc:.1%}")
    print(classification_report(comparison["my_label"], comparison[model_col], digits=3))

    classes = ["positive", "negative", "neutral"]
    cm = confusion_matrix(comparison["my_label"], comparison[model_col], labels=classes)
    cm_df = pd.DataFrame(cm, index=[f"true_{c}" for c in classes],
                              columns=[f"pred_{c}" for c in classes])
    print(cm_df)

## This is to see the extra time i'm going for FinBert how bad or good is it 
## mostly Where do the two models disagree with each other
disagreement = comparison[comparison["zeroshot_label"] != comparison["finbert_label"]]
print(f"\nModels disagree on {len(disagreement)}/{len(comparison)} hand-labeled headlines")