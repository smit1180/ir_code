"""Default model names and retrieval settings."""
from __future__ import annotations

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

STANCE_MODEL = "facebook/bart-large-mnli"

BM25_TOP_K = 100

SEMANTIC_TOP_K = 100

MAX_RERANK_CANDIDATES = 200

MAX_OUTPUT_PAIRS = 1000

NDCG_CUTOFFS = (5, 10)

PUBLISHED_2022_NDCG5 = {
    "relevance": 0.683,
    "quality": 0.913,
    "coherence": 0.458,
}

PAPER_2021_SYSTEM1 = {
    "task_year": "2021",
    "criterion": "relevance",
    "method": "Paper Table 2 System 1",
    "MAP": 0.0329,
    "nDCG@5": 0.0428,
    "nDCG@10": 0.0417,
}

CRITERIA = ("relevance", "quality", "coherence")

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
