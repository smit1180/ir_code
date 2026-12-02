"""Re-score saved Touché runs without rerunning retrieval/model inference.

This utility reads the already-created proposed_run.txt and official INTSEG
run files, then writes corrected MAP and trec_eval-style nDCG@5/@10 metrics.
It uses only Python's standard library and should finish in seconds.

Example Kaggle command:
python evaluate_touche_saved_runs.py \
  --proposed-run /kaggle/working/touche_results/proposed_run.txt \
  --relevance-qrels /kaggle/input/touche22/touche2022-task1-runs/touche-task1-2022-relevance-dedup.qrels \
  --quality-qrels /kaggle/input/touche22/touche2022-task1-runs/touche-task1-2022-quality-dedup.qrels \
  --coherence-qrels /kaggle/input/touche22/touche2022-task1-runs/touche-task1-2022-coherence-dedup.qrels \
  --paper-run-dir /kaggle/input/touche22/touche2022-task1-runs/touche2022-task1-runs/Daario-Naharis \
  --output-dir /kaggle/working/touche_results
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


PUBLISHED_INTSEG_NDCG5 = {
    "relevance": 0.683,
    "quality": 0.913,
    "coherence": 0.458,
}
RUN_EXTENSIONS = {".txt", ".run", ".trec", ".gz"}


def open_text(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def canonical_pair(pair: str) -> str:
    parts = [part.strip() for part in str(pair).split(",")]
    if len(parts) == 2:
        return ",".join(sorted(parts))
    return str(pair).strip()


def read_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    with open_text(path) as f:
        for line in f:
            columns = line.split()
            if len(columns) < 4:
                continue
            qid, pair = columns[0], canonical_pair(columns[2])
            try:
                grade = int(float(columns[3]))
            except ValueError:
                continue
            qrels[qid][pair] = grade
    if not qrels:
        raise ValueError(f"No qrels parsed from {path}")
    return dict(qrels)


def read_run_files(paths: Iterable[Path]) -> Dict[str, Dict[str, List[Tuple[str, float, int]]]]:
    """Return tag -> qid -> [(pair, score, rank)] from six-column TREC runs."""
    runs: Dict[str, Dict[str, List[Tuple[str, float, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    files = [p for p in paths if p.is_file() and p.suffix.lower() in RUN_EXTENSIONS]
    for path in files:
        with open_text(path) as f:
            for line in f:
                columns = line.split()
                if len(columns) < 6:
                    continue
                qid, pair, tag = columns[0], canonical_pair(columns[2]), columns[5]
                try:
                    rank = int(columns[3])
                    score = float(columns[4])
                except ValueError:
                    continue
                runs[tag][qid].append((pair, score, rank))

    normalized: Dict[str, Dict[str, List[Tuple[str, float, int]]]] = {}
    for tag, topics in runs.items():
        normalized[tag] = {}
        for qid, rows in topics.items():
            # TREC run rank is authoritative; score breaks any rank ties.
            normalized[tag][qid] = sorted(rows, key=lambda row: (row[2], -row[1]))
    return normalized


def ndcg_at_k(qrels: Dict[str, int], ranked: Sequence[Tuple[str, float, int]], k: int) -> float:
    # trec_eval's ndcg_cut uses the qrel grade itself as gain, not 2**grade-1.
    # Nonpositive grades (including Touché's -2 spam label) contribute zero.
    retrieved = ranked[:k]
    dcg = sum(
        max(qrels.get(pair, 0), 0) / math.log2(rank + 1)
        for rank, (pair, _score, _run_rank) in enumerate(retrieved, start=1)
    )
    ideal_grades = sorted((max(grade, 0) for grade in qrels.values()), reverse=True)[:k]
    idcg = sum(
        grade / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(qrels: Dict[str, int], ranked: Sequence[Tuple[str, float, int]]) -> float:
    # trec_eval's default relevance threshold is grade >= 1.
    relevant_count = sum(1 for grade in qrels.values() if grade >= 1)
    if relevant_count == 0:
        return 0.0
    hit_count = 0
    precision_sum = 0.0
    seen = set()
    for position, (pair, _score, _run_rank) in enumerate(ranked, start=1):
        if pair in seen:
            continue
        seen.add(pair)
        if qrels.get(pair, 0) >= 1:
            hit_count += 1
            precision_sum += hit_count / position
    return precision_sum / relevant_count


def score_run(qrels: Dict[str, Dict[str, int]], run: Dict[str, List[Tuple[str, float, int]]]):
    per_topic = []
    for qid, judgments in qrels.items():
        ranked = run.get(qid, [])
        per_topic.append({
            "qid": qid,
            "nDCG@5": ndcg_at_k(judgments, ranked, 5),
            "nDCG@10": ndcg_at_k(judgments, ranked, 10),
            "MAP": average_precision(judgments, ranked),
        })
    count = max(1, len(per_topic))
    summary = {
        metric: sum(row[metric] for row in per_topic) / count
        for metric in ("nDCG@5", "nDCG@10", "MAP")
    }
    return summary, per_topic


def run_paths(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Run path not found: {path}")
    return [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in RUN_EXTENSIONS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposed-run", type=Path, required=True)
    parser.add_argument("--relevance-qrels", type=Path, required=True)
    parser.add_argument("--quality-qrels", type=Path, required=True)
    parser.add_argument("--coherence-qrels", type=Path, required=True)
    parser.add_argument("--paper-run-dir", type=Path, required=True,
                        help="Daario-Naharis directory containing the paper's run*.txt files")
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/touche_results"))
    args = parser.parse_args()

    if not args.proposed_run.is_file():
        raise FileNotFoundError(f"Saved proposed run not found: {args.proposed_run}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    proposed_runs = read_run_files([args.proposed_run])
    if not proposed_runs:
        raise ValueError(f"No six-column run rows parsed from {args.proposed_run}")
    proposed_tag = next(iter(proposed_runs))

    paper_runs = read_run_files(run_paths(args.paper_run_dir))
    if not paper_runs:
        raise ValueError(f"No six-column paper run rows found under {args.paper_run_dir}")
    paper_run_paths = run_paths(args.paper_run_dir)
    print(f"Loaded saved proposed run: {args.proposed_run}")
    print(f"Loaded {len(paper_runs)} paper run tag(s) from {len(paper_run_paths)} file(s)")

    qrel_paths = {
        "relevance": args.relevance_qrels,
        "quality": args.quality_qrels,
        "coherence": args.coherence_qrels,
    }
    summary_rows = []
    topic_rows = []

    for criterion, qrel_path in qrel_paths.items():
        qrels = read_qrels(qrel_path)
        proposed_metrics, proposed_topics = score_run(qrels, proposed_runs[proposed_tag])
        summary_rows.append({
            "criterion": criterion,
            "method": "Proposed hybrid neural method",
            "run_tag": proposed_tag,
            **proposed_metrics,
        })
        topic_rows.extend({
            "criterion": criterion,
            "method": "Proposed hybrid neural method",
            **row,
        } for row in proposed_topics)

        scored_paper = []
        for tag, run in paper_runs.items():
            metrics, per_topic = score_run(qrels, run)
            scored_paper.append((metrics["nDCG@5"], tag, metrics, per_topic))
            summary_rows.append({
                "criterion": criterion,
                "method": "INTSEG paper run",
                "run_tag": tag,
                **metrics,
            })
            topic_rows.extend({
                "criterion": criterion,
                "method": f"INTSEG paper run: {tag}",
                **row,
            } for row in per_topic)

        best_score, best_tag, best_metrics, _ = max(scored_paper, key=lambda row: row[0])
        summary_rows.append({
            "criterion": criterion,
            "method": "Best INTSEG run by nDCG@5",
            "run_tag": best_tag,
            **best_metrics,
        })
        summary_rows.append({
            "criterion": criterion,
            "method": "Published INTSEG leaderboard reference",
            "run_tag": "official reference",
            "nDCG@5": PUBLISHED_INTSEG_NDCG5[criterion],
            "nDCG@10": "not available as published aggregate",
            "MAP": "not available as published aggregate",
        })

        print(
            f"{criterion}: proposed nDCG@5={proposed_metrics['nDCG@5']:.6f}, "
            f"nDCG@10={proposed_metrics['nDCG@10']:.6f}, MAP={proposed_metrics['MAP']:.6f}; "
            f"best INTSEG ({best_tag}) nDCG@5={best_score:.6f}, "
            f"nDCG@10={best_metrics['nDCG@10']:.6f}, MAP={best_metrics['MAP']:.6f}; "
            f"published nDCG@5={PUBLISHED_INTSEG_NDCG5[criterion]:.3f}"
        )

    summary_path = args.output_dir / "corrected_comparison_summary.csv"
    topics_path = args.output_dir / "corrected_per_topic_metrics.csv"
    fields = ["criterion", "method", "run_tag", "nDCG@5", "nDCG@10", "MAP"]
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    topic_fields = ["criterion", "method", "qid", "nDCG@5", "nDCG@10", "MAP"]
    with open(topics_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=topic_fields)
        writer.writeheader()
        writer.writerows(topic_rows)

    notes = [
        "These metrics were recomputed from the saved run files; retrieval and model inference were not rerun.",
        "nDCG uses linear gain equal to the qrel grade, with nonpositive grades contributing zero, matching trec_eval ndcg_cut.",
        "MAP uses relevance threshold 1. Pair ID order is canonicalized for matching.",
        "Published INTSEG nDCG@5 values are references only; the saved team run files are independently rescored above.",
    ]
    (args.output_dir / "corrected_metric_notes.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(f"Corrected summary: {summary_path}")
    print(f"Per-topic details: {topics_path}")


if __name__ == "__main__":
    main()
