"""Read and write Touché runs and compute retrieval metrics."""

from __future__ import annotations



import csv

import math

from collections import defaultdict

from pathlib import Path

from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple



from ir_code.common import log

from ir_code.config import PAPER_2021_SYSTEM1, PUBLISHED_2022_NDCG5

from ir_code.retrieval.inputs import read_text_file



def canonical_pair(pair: str) -> str:
    parts = [part.strip() for part in str(pair).split(",")]
    if len(parts) == 2:
        return ",".join(sorted(parts))
    return str(pair).strip()

def read_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    with read_text_file(path) as f:
        for line in f:
            cols = line.split()
            if len(cols) < 4:
                continue
            qid, pair, rel = cols[0], cols[2], int(float(cols[3]))
            qrels[qid][canonical_pair(pair)] = rel
    return dict(qrels)

def ndcg_at_k(qrels_for_topic: Dict[str, int], ranked_pairs: Sequence[Tuple[str, float]], k: int) -> float:
    retrieved = [pair for pair, _ in ranked_pairs[:k]]

    def gain(rel: int) -> float:
        # trec_eval's ndcg_cut uses the qrel grade directly as gain and only
        # accumulates positive gains; grades <= 0 therefore contribute zero.
        return float(rel) if rel > 0 else 0.0

    dcg = sum(gain(qrels_for_topic.get(pair, 0)) / math.log2(rank + 1)
              for rank, pair in enumerate(retrieved, start=1))
    ideal = sorted(qrels_for_topic.values(), reverse=True)[:k]
    idcg = sum(gain(rel) / math.log2(rank + 1)
               for rank, rel in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0.0 else 0.0

def average_precision(qrels_for_topic: Dict[str, int], ranked_pairs: Sequence[Tuple[str, float]]) -> float:
    relevant_count = sum(1 for rel in qrels_for_topic.values() if rel > 0)
    if relevant_count == 0:
        return 0.0
    hit_count = 0
    precision_sum = 0.0
    seen = set()
    for rank, (pair, _) in enumerate(ranked_pairs, start=1):
        if pair in seen:
            continue
        seen.add(pair)
        if qrels_for_topic.get(pair, 0) > 0:
            hit_count += 1
            precision_sum += hit_count / rank
    return precision_sum / relevant_count

def evaluate_run(qrels: Dict[str, Dict[str, int]],
                 ranked_by_qid: Dict[str, List[Tuple[str, float]]],
                 all_qids: Sequence[str]) -> Tuple[dict, List[dict]]:
    per_topic = []
    for qid in all_qids:
        topic_qrels = qrels.get(qid, {})
        ranked = ranked_by_qid.get(qid, [])
        row = {
            "qid": qid,
            "nDCG@5": ndcg_at_k(topic_qrels, ranked, 5),
            "nDCG@10": ndcg_at_k(topic_qrels, ranked, 10),
            "MAP": average_precision(topic_qrels, ranked),
        }
        per_topic.append(row)
    n = max(1, len(per_topic))
    summary = {
        name: sum(row[name] for row in per_topic) / n
        for name in ("nDCG@5", "nDCG@10", "MAP")
    }
    return summary, per_topic

def parse_run_file(path: Path) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
    """Read Touché's qid stance pair rank score tag format (six columns)."""
    grouped: Dict[str, Dict[str, List[Tuple[str, float]]]] = defaultdict(lambda: defaultdict(list))
    try:
        with read_text_file(path) as f:
            for line in f:
                cols = line.split()
                if len(cols) < 6:
                    continue
                qid, tag = cols[0], cols[5]
                pair = cols[2]
                try:
                    score = float(cols[4])
                except ValueError:
                    continue
                grouped[tag][qid].append((canonical_pair(pair), score))
    except (OSError, UnicodeError):
        return {}
    for tag in grouped:
        for qid in grouped[tag]:
            grouped[tag][qid].sort(key=lambda x: x[1], reverse=True)
    return grouped

def find_intseg_runs(input_root: Path, explicit_path: Optional[Path]) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
    candidates: List[Path] = []
    if explicit_path is not None:
        if explicit_path.is_dir():
            candidates.extend(p for p in explicit_path.rglob("*") if p.is_file())
        elif explicit_path.is_file():
            candidates.append(explicit_path)
    else:
        candidates = [p for p in input_root.rglob("*") if p.is_file()]

    output: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
    supported = {".txt", ".run", ".trec", ".gz"}
    for path in candidates:
        if path.suffix.lower() not in supported:
            continue
        # Keep scanning even when the filename is generic (for example run.txt),
        # because the INTSEG method tag is often only in the last run column.
        parsed = parse_run_file(path)
        for tag, qid_map in parsed.items():
            if explicit_path is not None or "intseg" in tag.lower() or "intseg" in str(path).lower():
                if tag not in output:
                    output[tag] = qid_map
                else:
                    for qid, rows in qid_map.items():
                        output[tag].setdefault(qid, []).extend(rows)
    return output

def write_run_file(path: Path, topics: Dict[str, str], ranked_pairs: Dict[str, List[dict]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for qid in topics:
            for rank, item in enumerate(ranked_pairs.get(qid, []), start=1):
                f.write(f"{qid} {item['stance']} {item['pair']} {rank} {item['score']:.8f} HYBRID_CE_NLI\n")

def write_pair_csv(path: Path, topics: Dict[str, str], ranked_pairs: Dict[str, List[dict]]) -> None:
    fields = ["qid", "topic", "stance", "pair", "rank", "score", "sentence_a",
              "sentence_b", "text_a", "text_b", "cross_encoder_mean",
              "pair_coherence", "stance_confidence"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for qid, topic in topics.items():
            for rank, item in enumerate(ranked_pairs.get(qid, []), start=1):
                writer.writerow({"qid": qid, "topic": topic, "rank": rank, **item})

def write_evaluation(output_dir: Path, topics: Dict[str, str], qrel_paths: Dict[str, Optional[Path]],
                     proposed: Dict[str, List[dict]], paper_runs: Dict[str, dict]) -> None:
    summary_rows = []
    per_topic_rows = []
    qids = list(topics)
    proposed_ranked = {
        qid: [(item["pair"], float(item["score"])) for item in proposed.get(qid, [])]
        for qid in qids
    }

    for criterion, qrel_path in qrel_paths.items():
        if qrel_path is None:
            continue
        qrels = read_qrels(qrel_path)
        metrics, per_topic = evaluate_run(qrels, proposed_ranked, qids)
        summary_rows.append({
            "task_year": "2022", "criterion": criterion,
            "method": "Proposed hybrid neural method", **metrics,
        })
        for row in per_topic:
            per_topic_rows.append({"criterion": criterion, "method": "Proposed hybrid neural method", **row})

        if paper_runs:
            scored_runs = []
            for tag, run in paper_runs.items():
                run_metrics, run_per_topic = evaluate_run(qrels, run, qids)
                scored_runs.append((run_metrics["nDCG@5"], tag, run_metrics, run_per_topic))
            _, best_tag, best_metrics, best_per_topic = max(scored_runs, key=lambda x: x[0])
            summary_rows.append({
                "task_year": "2022", "criterion": criterion,
                "method": f"Best discovered INTSEG run: {best_tag}", **best_metrics,
            })
            for row in best_per_topic:
                per_topic_rows.append({"criterion": criterion, "method": f"INTSEG: {best_tag}", **row})

        # Published organizer score is a reference for nDCG@5 only. If the
        # INTSEG run files were uploaded, the row above supplies all metrics.
        summary_rows.append({
            "task_year": "2022", "criterion": criterion,
            "method": "Published INTSEG leaderboard reference",
            "nDCG@5": PUBLISHED_2022_NDCG5[criterion],
            "nDCG@10": "not reported without run file",
            "MAP": "not reported without run file",
        })

    summary_rows.append(PAPER_2021_SYSTEM1.copy())

    summary_path = output_dir / "comparison_summary.csv"
    fieldnames = ["task_year", "criterion", "method", "nDCG@5", "nDCG@10", "MAP"]
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(output_dir / "per_topic_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        fields = ["criterion", "method", "qid", "nDCG@5", "nDCG@10", "MAP"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_topic_rows)

    notes = [
        "Evaluation uses the uploaded Touché CLEF 2022 topics and qrels.",
        "Unjudged pairs receive relevance 0; pair order is canonicalized because a sentence pair is unordered.",
        "MAP treats qrel grades > 0 as relevant. nDCG uses the positive qrel grade as linear gain, matching trec_eval ndcg_cut.",
        "Official 2022 INTSEG leaderboard nDCG@5 references: relevance 0.683, quality 0.913, coherence 0.458.",
        "The paper's exact Table 2 System 1 values are on Touché 2021 topics: MAP 0.0329, nDCG@5 0.0428, nDCG@10 0.0417. They are listed separately and are not a direct 2022 comparison.",
        "The paper does not print exact aggregate 2022 MAP/nDCG@10 values. Upload the official INTSEG run files to calculate them on these qrels.",
        "This implementation does not train on the 2022 test qrels. It uses pretrained models and fixed pair-scoring weights.",
    ]
    (output_dir / "comparison_notes.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")

    log(f"Saved metrics: {summary_path}")
    for row in summary_rows:
        if row.get("task_year") == "2022":
            log(f"{row['criterion']} | {row['method']} | nDCG@5={row['nDCG@5']} | "
                f"nDCG@10={row['nDCG@10']} | MAP={row['MAP']}")
