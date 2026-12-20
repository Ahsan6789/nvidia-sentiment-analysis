"""
step 3: Zero-shot sentiment classifier.
For each NVIDIA headline, compare its embedding to three label-vectors
(positive / negative / neutral news) and pick the closest.
Saves the predictions plus confidence scores.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

HEADLINES_PATH = "data/nvidia_news.csv"
EMBEDDINGS_PATH = "data/nvidia_embeddings.npy"
OUTPUT_PATH = "data/nvidia_predictions.csv"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

## defining the labels for the headlines we have extracted
LABEL_SENTENCES = {
    "positive": "Good news. The stock will rise. Bullish for shareholders.",
    "negative": "Bad news. The stock will fall. Bearish for shareholders.",
    "neutral":  "Routine market update. No clear impact on the stock.",
}

## headlines loading + precomputed embeddings 
print("Loading data...")
df = pd.read_csv(HEADLINES_PATH)
H = np.load(EMBEDDINGS_PATH)
print(f"Headlines: {len(df):,}, Embeddings shape: {H.shape}")

## i embed the labels using the same model the sentence-transformers/all-MiniLM-L6-v2
print(f"\nLoading model and embedding labels...")
model = SentenceTransformer(MODEL_NAME)
label_names = list(LABEL_SENTENCES.keys())
label_sentences = list(LABEL_SENTENCES.values())
L = model.encode(label_sentences, normalize_embeddings=True)
print(f"Label embeddings shape: {L.shape}")

## cosine similarity: so i'm going with every headline vs 3 labels just created 
sims = H @ L.T
print(f"\nSimilarity matrix shape: {sims.shape}")

## now picking the best label for each headline
best = sims.argmax(axis=1)
confidence = sims.max(axis=1)
pred_label = [label_names[i] for i in best]

df["predicted_label"] = pred_label
df["confidence"] = confidence
for i, name in enumerate(label_names):
    df[f"sim_{name}"] = sims[:, i]

## save the results 
Path("data").mkdir(exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved predictions to {OUTPUT_PATH}")

## Looking at the result how it has appeared 
print(f"\nLabel distribution:")
## if i get to see imbalanced distribution then need to change either the data or the labels 
print(df["predicted_label"].value_counts())
print(f"\nMean confidence by label:")
print(df.groupby("predicted_label")["confidence"].mean().round(3))


## This is a bit of sanity check of the model 
print(f"\n--- 3 most confident headlines per label ---")
for name in label_names:
    subset = df[df["predicted_label"] == name].sort_values("confidence", ascending=False)
    print(f"\n{name.upper()} (top 3 most confident):")
    for _, row in subset.head(3).iterrows():
        print(f"  {row['confidence']:.3f} — {row['headline'][:120]}")