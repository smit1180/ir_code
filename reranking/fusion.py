"""Fit development-only score fusion and rank held-out candidates."""

from __future__ import annotations



from typing import Dict, Iterable, List, Optional, Sequence, Tuple



from ir_code.common import log

from ir_code.config import CRITERIA



def percentile(values: Sequence[float]) -> List[float]:
    import numpy as np
    array = np.asarray(values, dtype=float)
    if len(array) <= 1:
        return [0.5] * len(array)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=float)
    ranks[order] = np.arange(len(array), dtype=float)
    return (ranks / (len(array) - 1)).tolist()

def feature_vectors(candidates, neural, qids, criterion_index):
    matrix: Dict[str, Dict[str, List[float]]] = {}
    for qid in qids:
        rows = candidates.get(qid, [])
        if not rows:
            matrix[qid] = {}
            continue
        nn_scores = [neural.get(qid, {}).get(row["pair"], [0.0] * len(CRITERIA))[criterion_index] for row in rows]
        nn_rank = percentile(nn_scores)
        # The CSV's score values can tie. Its saved rank preserves the actual
        # previous ordering, so use descending rank as the baseline feature.
        old_rank = percentile([-float(row["rank"]) for row in rows])
        matrix[qid] = {}
        for row, nscore, oscore in zip(rows, nn_rank, old_rank):
            matrix[qid][row["pair"]] = [
                float(nscore), float(oscore),
                float(max(0.0, min(1.0, row["coherence"]))),
                float(max(0.0, min(1.0, row["stance_confidence"]))),
            ]
    return matrix

def fit_fusion(dev_qids, candidates, dev_neural, qrels, train_scale, args):
    import numpy as np
    fusion = {}
    for ci, criterion in enumerate(CRITERIA):
        features = []
        targets = []
        labeled_qids = set()
        feature_map = feature_vectors(candidates, dev_neural, dev_qids, ci)
        for qid in dev_qids:
            for pair, judgments in qrels[criterion].get(qid, {}).items():
                row_features = feature_map.get(qid, {}).get(pair)
                if row_features is not None:
                    features.append([1.0] + row_features)
                    targets.append(max(0.0, float(judgments)) / max(1.0, train_scale[criterion]))
                    labeled_qids.add(qid)
        if len(features) >= args.min_fusion_pairs and len(labeled_qids) >= args.min_fusion_topics:
            x = np.asarray(features, dtype=float)
            y = np.asarray(targets, dtype=float)
            penalty = np.eye(x.shape[1], dtype=float) * 2.0
            penalty[0, 0] = 0.0
            weights = np.linalg.solve(x.T @ x + penalty, x.T @ y)
            fusion[criterion] = weights.tolist()
        else:
            # Sparse development labels cannot reliably estimate five weights.
            # Fall back to the saved order instead of fitting an unstable blend.
            fusion[criterion] = [0.0, 0.0, 1.0, 0.0, 0.0]
            log(f"Dev fusion for {criterion}: only {len(features)} judged candidate pairs "
                f"across {len(labeled_qids)} topics; preserving saved rank")
            continue
        log(f"Dev fusion for {criterion}: fitted on {len(features)} judged candidate pairs "
            f"across {len(labeled_qids)} topics")
    return fusion

def score_with_fusion(candidates, neural, qids, fusion):
    import numpy as np
    output: Dict[str, Dict[str, Dict[str, float]]] = {criterion: {} for criterion in CRITERIA}
    for ci, criterion in enumerate(CRITERIA):
        feature_map = feature_vectors(candidates, neural, qids, ci)
        weights = np.asarray(fusion[criterion], dtype=float)
        for qid in qids:
            rows = candidates.get(qid, [])
            output[criterion][qid] = {}
            for row in rows:
                features = feature_map.get(qid, {}).get(row["pair"])
                if features is None:
                    continue
                output[criterion][qid][row["pair"]] = float(np.dot(weights, [1.0] + features))
    return output
