"""Score sentence relevance and stance, then build and rank same-stance pairs."""

from __future__ import annotations



from concurrent.futures import ThreadPoolExecutor

import math

from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple



from ir_code.config import MAX_RERANK_CANDIDATES



def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -60.0))
    return z / (1.0 + z)

def classify_stance(query: str, records: List[dict], classifiers, batch_size: int) -> None:
    if not records:
        return
    labels = ["supports", "opposes"]
    hypothesis = f"This argument {{}} the claim: {query}"
    if not isinstance(classifiers, (list, tuple)):
        classifiers = [classifiers]

    def predict(classifier, items):
        outputs = classifier(
            [item["text"] for item in items],
            candidate_labels=labels,
            hypothesis_template=hypothesis,
            multi_label=False,
            batch_size=batch_size,
        )
        return [outputs] if isinstance(outputs, dict) else outputs

    if len(classifiers) == 1:
        outputs = predict(classifiers[0], records)
    else:
        # Each pipeline is a separate model replica placed on its own GPU.
        # Split candidates and run both replicas concurrently.
        width = math.ceil(len(records) / len(classifiers))
        ranges = [(start, min(start + width, len(records)))
                  for start in range(0, len(records), width)]
        outputs = [None] * len(records)
        with ThreadPoolExecutor(max_workers=len(classifiers)) as executor:
            futures = [
                executor.submit(predict, classifiers[i], records[start:end])
                for i, (start, end) in enumerate(ranges)
            ]
            for (start, end), future in zip(ranges, futures):
                outputs[start:end] = future.result()

    for item, output in zip(records, outputs):
        label = output["labels"][0].lower()
        item["stance"] = "PRO" if label == "supports" else "CON"
        item["stance_confidence"] = float(output["scores"][0])

def rank_sentence_pairs(query: str, candidates: List[dict], gpu_devices: List[str],
                        cross_encoder, cross_encoder_pool, stance_classifiers,
                        embedding_model, embedding_pool,
                        output_limit: int) -> List[dict]:
    import numpy as np

    if not candidates:
        return []
    candidates = candidates[:MAX_RERANK_CANDIDATES]

    pairs = [(query, item["text"]) for item in candidates]
    if cross_encoder_pool is not None:
        ce_scores = cross_encoder.predict(
            pairs, batch_size=32, show_progress_bar=False,
            convert_to_numpy=True, pool=cross_encoder_pool, chunk_size=64,
        )
    else:
        ce_scores = cross_encoder.predict(
            pairs, batch_size=32, show_progress_bar=False,
            convert_to_numpy=True, device=gpu_devices[0],
        )
    ce_scores = np.asarray(ce_scores).reshape(-1)
    low = float(np.min(ce_scores))
    high = float(np.max(ce_scores))
    denom = max(high - low, 1e-8)
    for item, score in zip(candidates, ce_scores):
        item["cross_encoder"] = float(score)
        item["relevance_norm"] = float((float(score) - low) / denom)

    # Query-conditioned NLI: the topic is part of each hypothesis. Unlike the
    # old notebook's classifier call, this does not classify sentences alone.
    classify_stance(query, candidates, stance_classifiers, batch_size=8)

    encode_kwargs = {
        "batch_size": 64,
        "convert_to_numpy": True,
        "normalize_embeddings": True,
        "show_progress_bar": False,
    }
    if embedding_pool is not None:
        encode_kwargs.update(pool=embedding_pool, chunk_size=64)
    vectors = embedding_model.encode([item["text"] for item in candidates], **encode_kwargs).astype("float32", copy=False)
    for i, item in enumerate(candidates):
        item["pair_embedding"] = vectors[i]

    by_stance = {"PRO": [], "CON": []}
    for item in candidates:
        by_stance[item["stance"]].append(item)

    ranked_pairs: List[dict] = []
    seen_pair_keys = set()
    for stance, items in by_stance.items():
        # Items already arrive in lexical/semantic fusion order, but use the
        # cross-encoder scores when selecting candidates for pair generation.
        items = sorted(items, key=lambda x: x["cross_encoder"], reverse=True)
        for i in range(len(items)):
            left = items[i]
            for j in range(i + 1, len(items)):
                right = items[j]
                if left["sid"] == right["sid"]:
                    continue
                a, b = sorted((left["sid"], right["sid"]))
                pair_key = f"{a},{b}"
                if pair_key in seen_pair_keys:
                    continue
                seen_pair_keys.add(pair_key)

                cosine = float(np.dot(left["pair_embedding"], right["pair_embedding"]))
                # Transparent heuristic: individual relevance, sentence
                # compatibility, and stance confidence. These weights are
                # fixed before test evaluation; do not tune on test qrels.
                relevance = (left["relevance_norm"] + right["relevance_norm"]) / 2.0
                coherence = max(0.0, min(1.0, cosine))
                stance_conf = (left["stance_confidence"] + right["stance_confidence"]) / 2.0
                score = 0.65 * relevance + 0.20 * coherence + 0.15 * stance_conf
                ranked_pairs.append({
                    "pair": pair_key,
                    "stance": stance,
                    "score": float(score),
                    "sentence_a": a,
                    "sentence_b": b,
                    "text_a": left["text"] if left["sid"] == a else right["text"],
                    "text_b": right["text"] if right["sid"] == b else left["text"],
                    "cross_encoder_mean": float((left["cross_encoder"] + right["cross_encoder"]) / 2.0),
                    "pair_coherence": coherence,
                    "stance_confidence": stance_conf,
                })

    ranked_pairs.sort(key=lambda x: x["score"], reverse=True)
    return ranked_pairs[:output_limit]
