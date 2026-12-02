"""Retrieve corpus-wide semantic neighbors with the pretrained sentence encoder."""

from __future__ import annotations



import heapq

from pathlib import Path

from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple



from ir_code.common import log

from ir_code.retrieval.inputs import iter_corpus_sentences



def semantic_candidates(
    corpus_path: Path,
    topics: Dict[str, str],
    top_k: int,
    embedding_model,
    embedding_pool,
    batch_size: int,
) -> Dict[str, List[dict]]:
    """One streaming embedding pass; retains only top-k results per topic.

    If an embedding_pool is supplied, Sentence Transformers distributes each
    batch across its persistent GPU worker processes.
    """
    import numpy as np

    qids = list(topics)
    encode_options = {
        "batch_size": batch_size,
        "convert_to_numpy": True,
        "normalize_embeddings": True,
        "show_progress_bar": False,
    }
    if embedding_pool is not None:
        encode_options.update(pool=embedding_pool, chunk_size=256)
    q_vectors = embedding_model.encode(
        [topics[q] for q in qids], batch_size=32, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False,
        **({"pool": embedding_pool, "chunk_size": 32} if embedding_pool is not None else {}),
    ).astype("float32", copy=False)
    heaps: Dict[str, list] = {qid: [] for qid in qids}
    seen: Dict[str, set] = {qid: set() for qid in qids}

    batch_ids: List[str] = []
    batch_texts: List[str] = []
    seen_count = 0
    stream_chunk_size = max(batch_size * 8, 512) if embedding_pool is not None else batch_size

    def process_batch() -> None:
        nonlocal batch_ids, batch_texts, seen_count
        if not batch_texts:
            return
        vectors = embedding_model.encode(batch_texts, **encode_options).astype("float32", copy=False)
        sims = vectors @ q_vectors.T
        for col, qid in enumerate(qids):
            scores = sims[:, col]
            take = min(top_k, len(scores))
            if take < len(scores):
                local = np.argpartition(scores, -take)[-take:]
            else:
                local = np.arange(len(scores))
            heap = heaps[qid]
            accepted = seen[qid]
            for ix in local:
                sid = batch_ids[int(ix)]
                if sid in accepted:
                    continue
                score = float(scores[int(ix)])
                entry = (score, sid, batch_texts[int(ix)])
                if len(heap) < top_k:
                    heapq.heappush(heap, entry)
                    accepted.add(sid)
                elif score > heap[0][0]:
                    removed = heapq.heapreplace(heap, entry)
                    accepted.discard(removed[1])
                    accepted.add(sid)
        seen_count += len(batch_texts)
        if seen_count and seen_count % 50_000 < len(batch_texts):
            log(f"Semantic scan encoded about {seen_count:,} sentences")
        batch_ids, batch_texts = [], []

    for sid, text in iter_corpus_sentences(corpus_path):
        batch_ids.append(sid)
        batch_texts.append(text)
        if len(batch_texts) >= stream_chunk_size:
            process_batch()
    process_batch()

    result: Dict[str, List[dict]] = {}
    for qid, heap in heaps.items():
        ordered = sorted(heap, key=lambda x: x[0], reverse=True)
        result[qid] = [
            {"sid": sid, "text": text, "semantic": score, "semantic_rank": rank}
            for rank, (score, sid, text) in enumerate(ordered, start=1)
        ]
    return result
