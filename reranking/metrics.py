"""Compute reranker metrics and candidate-pool coverage."""

from __future__ import annotations



import math

from collections import defaultdict

from pathlib import Path

from typing import Dict, Iterable, List, Optional, Sequence, Tuple



from ir_code.config import CRITERIA

from ir_code.reranking.data import canonical_pair, open_text



def metric_ndcg(judgments: Dict[str, int], ranked: Sequence[Tuple[str, float]], k: int) -> float:
    dcg = sum(max(judgments.get(pair, 0), 0) / math.log2(rank + 1)
              for rank, (pair, _score) in enumerate(ranked[:k], start=1))
    ideal = sorted((max(grade, 0) for grade in judgments.values()), reverse=True)[:k]
    idcg = sum(grade / math.log2(rank + 1) for rank, grade in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0

def metric_ap(judgments: Dict[str, int], ranked: Sequence[Tuple[str, float]]) -> float:
    relevant_count = sum(grade >= 1 for grade in judgments.values())
    if not relevant_count:
        return 0.0
    hits, total, seen = 0, 0.0, set()
    for position, (pair, _score) in enumerate(ranked, start=1):
        if pair in seen:
            continue
        seen.add(pair)
        if judgments.get(pair, 0) >= 1:
            hits += 1
            total += hits / position
    return total / relevant_count

def score_run(qrels, run):
    topic_rows = []
    for qid, judgments in qrels.items():
        ranked = run.get(qid, [])
        topic_rows.append({
            "qid": qid,
            "nDCG@5": metric_ndcg(judgments, ranked, 5),
            "nDCG@10": metric_ndcg(judgments, ranked, 10),
            "MAP": metric_ap(judgments, ranked),
        })
    count = max(1, len(topic_rows))
    summary = {name: sum(row[name] for row in topic_rows) / count for name in ("nDCG@5", "nDCG@10", "MAP")}
    return summary, topic_rows

def read_run_directory(path: Optional[Path]):
    runs: Dict[str, Dict[str, List[Tuple[str, float, int]]]] = defaultdict(lambda: defaultdict(list))
    if path is None or not path.is_dir():
        return {}
    extensions = {".txt", ".run", ".trec", ".gz"}
    for run_path in path.rglob("*"):
        if not run_path.is_file() or run_path.suffix.lower() not in extensions:
            continue
        with open_text(run_path) as stream:
            for line in stream:
                columns = line.split()
                if len(columns) < 6:
                    continue
                try:
                    qid, pair, rank, score, tag = columns[0], canonical_pair(columns[2]), int(columns[3]), float(columns[4]), columns[5]
                except ValueError:
                    continue
                runs[tag][qid].append((pair, score, rank))
    normalized = {}
    for tag, topics in runs.items():
        normalized[tag] = {
            qid: [(pair, score) for pair, score, _rank in sorted(rows, key=lambda row: (row[2], -row[1]))]
            for qid, rows in topics.items()
        }
    return normalized

def candidate_run(candidates, criterion_scores):
    run = {}
    for qid, rows in candidates.items():
        values = criterion_scores.get(qid, {})
        ranked = [(row["pair"], values[row["pair"]]) for row in rows if row["pair"] in values]
        run[qid] = sorted(ranked, key=lambda item: item[1], reverse=True)
    return run

def original_run(candidates):
    return {
        qid: [(row["pair"], row["old_score"]) for row in sorted(rows, key=lambda row: row["rank"])]
        for qid, rows in candidates.items()
    }

def coverage_rows(qrels, candidates, topics):
    rows = []
    for criterion in CRITERIA:
        topic_recalls = []
        total_positive = total_hits = total_judged = total_judged_hits = 0
        for qid in topics:
            judgments = qrels[criterion].get(qid, {})
            pool = {row["pair"] for row in candidates.get(qid, [])}
            positives = {pair for pair, grade in judgments.items() if grade > 0}
            judged_hits = len(pool.intersection(judgments))
            hits = len(pool.intersection(positives))
            if positives:
                topic_recalls.append(hits / len(positives))
            total_positive += len(positives)
            total_hits += hits
            total_judged += len(judgments)
            total_judged_hits += judged_hits
        rows.append({
            "criterion": criterion,
            "judged_pairs": total_judged,
            "candidate_pairs": sum(len(candidates.get(qid, [])) for qid in topics),
            "positive_qrel_pairs": total_positive,
            "positive_pairs_in_candidates": total_hits,
            "positive_pair_recall_micro": total_hits / total_positive if total_positive else 0.0,
            "positive_pair_recall_macro": sum(topic_recalls) / len(topic_recalls) if topic_recalls else 0.0,
            "judged_pair_coverage": total_judged_hits / total_judged if total_judged else 0.0,
        })
    return rows
