"""
Block 2: Embed every NVIDIA headline into a 384-dimension vector
using the sentence-transformers library and the all-MiniLM-L6-v2 model.
Saves the embeddings as a NumPy file for the next step.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

INPUT_PATH = "data/nvidia_news.csv"
OUTPUT_EMB_PATH = "data/nvidia_embeddings.npy"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

## loading the headlines 
print(f"Loading {INPUT_PATH}")
df = pd.read_csv(INPUT_PATH)
print(f"Loaded {len(df):,} headlines")

## loading the embedding model and hope this works 
## First run: downloads ~80 MB. Later runs: loads from cache instantly.
## if possible i can try with much complexwork with a LLM

print(f"\nLoading model {MODEL_NAME}... (first run downloads ~80 MB)")
model = SentenceTransformer(MODEL_NAME)
print("Well, good for you the model is succesfully loaded.")

## Embeding all of the headlines
## length-1 vectors so dot product = cosine similarity
print(f"\nEmbedding {len(df):,} headlines")
headlines = df["headline"].astype(str).tolist()
embeddings = model.encode(
    headlines,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,  
)
print(f"Embeddings shape: {embeddings.shape}") 

# Now that i have the shape so the embeding is done
Path("data").mkdir(exist_ok=True)
np.save(OUTPUT_EMB_PATH, embeddings)
print(f"\nSaved embeddings to {OUTPUT_EMB_PATH}")
print(f"File size: {Path(OUTPUT_EMB_PATH).stat().st_size / 1024 / 1024:.1f} MB")

## this is the sanity check parti'm trying to see nearest neighbours of one headline
print("\n --- Sanity check ---")
# so i'm going for a random headline and find its 5 nearest neighbours
query_idx = 1000
query_vec = embeddings[query_idx]
sims = embeddings @ query_vec  # dot product of normalized vectors = cosine similarity
top_5 = np.argsort(-sims)[:6]  # top 6 including itself

print(f"\nQuery headline: {headlines[query_idx]}")
print(f"\n5 most similar headlines:")
for rank, i in enumerate(top_5):
    if i == query_idx:
        continue
    print(f"  {sims[i]:.3f} — {headlines[i][:120]}")