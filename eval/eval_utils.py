import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import time

# Load SentenceTransformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

def semantic_similarity(pred, true):
    """Compute cosine similarity between generated and ground-truth answers."""
    emb1 = model.encode([pred])
    emb2 = model.encode([true])
    return float(cosine_similarity(emb1, emb2)[0][0])

def compute_metrics(results):
    """Aggregate and compute mean statistics."""
    df = pd.DataFrame(results)
    summary = {
        "mean_similarity": df["similarity"].mean(),
        "mean_latency": df["latency"].mean(),
        "test_count": len(df)
    }
    return df, summary
