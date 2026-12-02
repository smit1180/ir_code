"""Run topic-held-out cross-validation for the Touché pair reranker."""

from __future__ import annotations



import argparse

import csv

import hashlib

import json

import random

import time

from pathlib import Path

from typing import Dict, Iterable, List, Optional, Sequence, Tuple



from ir_code.common import log

from ir_code.config import CRITERIA, MODEL_NAME

from ir_code.reranking.data import build_examples, discover_inputs, ids_needed, lookup_missing_texts, merge_qrels, read_candidates, read_qrels, read_topics

from ir_code.reranking.fusion import fit_fusion, score_with_fusion

from ir_code.reranking.metrics import candidate_run, coverage_rows, original_run, read_run_directory, score_run

from ir_code.reranking.model import fit_fold_model, predict_candidates



def fingerprint(candidate_path, qrel_paths, args, corpus_path, topics_path) -> str:
    pieces = {
        "implementation_version": 2,
        "candidate": [str(candidate_path.resolve()), candidate_path.stat().st_size, candidate_path.stat().st_mtime_ns],
        "qrels": {key: [str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns] for key, path in qrel_paths.items()},
        "corpus": [str(corpus_path.resolve()), corpus_path.stat().st_size, corpus_path.stat().st_mtime_ns],
        "topics": [str(topics_path.resolve()), topics_path.stat().st_size, topics_path.stat().st_mtime_ns],
        "model": args.model_name, "folds": args.folds, "seed": args.seed,
        "epochs": args.epochs, "max_length": args.max_length,
        "batch_size": args.batch_size, "max_train_pairs_per_topic": args.max_train_pairs_per_topic,
        "max_dev_pairs_per_topic": args.max_dev_pairs_per_topic,
        "dev_topics": args.dev_topics,
        "min_fusion_pairs": args.min_fusion_pairs,
        "min_fusion_topics": args.min_fusion_topics,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
        "pairwise_weight": args.pairwise_weight, "patience": args.patience,
    }
    return hashlib.sha256(json.dumps(pieces, sort_keys=True).encode("utf-8")).hexdigest()

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--candidate-csv", type=Path, default=Path("/kaggle/working/touche_recall_expanded/proposed_pairs.csv"))
    parser.add_argument("--paper-run-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/touche_cv_reranker_v2"))
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--max-train-pairs-per-topic", type=int, default=256)
    parser.add_argument("--max-dev-pairs-per-topic", type=int, default=512)
    parser.add_argument("--dev-topics", type=int, default=10,
                        help="Development topics per fold; remaining non-test topics are used for training")
    parser.add_argument("--min-fusion-pairs", type=int, default=50,
                        help="Minimum labeled candidate pairs before fitting fusion weights")
    parser.add_argument("--min-fusion-topics", type=int, default=5,
                        help="Minimum distinct development topics before fitting fusion weights")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--pairwise-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-fold-checkpoints", action="store_true")
    parser.add_argument("--no-resume", action="store_true", help="Recompute CV folds even if valid fold predictions exist")
    args = parser.parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")

    start_time = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path, topics_path, qrel_paths, discovered_paper_dir = discover_inputs(args.input_root)
    paper_dir = args.paper_run_dir or discovered_paper_dir
    topics = read_topics(topics_path)
    qrels = {criterion: read_qrels(qrel_paths[criterion]) for criterion in CRITERIA}
    candidates, text_by_sid = read_candidates(args.candidate_csv)
    merged = merge_qrels(qrels)

    qids = sorted(qid for qid in topics if qid in merged and qid in candidates)
    if len(qids) < args.folds + 2:
        raise ValueError(f"Need at least folds+2 topics with qrels and saved candidates; found {len(qids)}")
    missing_count = lookup_missing_texts(corpus_path, ids_needed(merged), text_by_sid)
    examples_by_qid = build_examples(merged, topics, text_by_sid)
    qids = sorted(qid for qid in qids if qid in examples_by_qid)

    log(f"Topics with candidates and judged training examples: {len(qids)}")
    log(f"Candidate pairs total: {sum(len(candidates.get(qid, [])) for qid in qids):,}")
    log(f"Corpus sentence IDs still unavailable: {missing_count:,}")
    if len(qids) < args.folds + 2:
        raise ValueError("Too few usable topics after resolving sentence text")

    rng = random.Random(args.seed)
    shuffled = qids[:]
    rng.shuffle(shuffled)
    folds = [shuffled[index::args.folds] for index in range(args.folds)]
    model_fingerprint = fingerprint(args.candidate_csv, qrel_paths, args, corpus_path, topics_path)

    # Corrected trec_eval-style comparison of the original saved ordering.
    original = original_run(candidates)
    summary_rows = []
    per_topic_rows = []
    for criterion in CRITERIA:
        baseline_metrics, baseline_topics = score_run(qrels[criterion], original)
        summary_rows.append({"criterion": criterion, "method": "Original saved candidate order", **baseline_metrics})
        per_topic_rows.extend({"criterion": criterion, "method": "Original saved candidate order", **row} for row in baseline_topics)

    paper_runs = read_run_directory(paper_dir)
    paper_best = {}
    for criterion in CRITERIA:
        scored = []
        for tag, run in paper_runs.items():
            metrics, topics_metrics = score_run(qrels[criterion], run)
            scored.append((metrics["nDCG@5"], tag, metrics, topics_metrics))
            summary_rows.append({"criterion": criterion, "method": f"INTSEG run: {tag}", **metrics})
        if scored:
            _value, tag, metrics, topics_metrics = max(scored, key=lambda row: row[0])
            paper_best[criterion] = (tag, metrics)
            per_topic_rows.extend({"criterion": criterion, "method": f"Best INTSEG: {tag}", **row} for row in topics_metrics)

    all_oof_scores: Dict[str, Dict[str, Dict[str, float]]] = {criterion: {} for criterion in CRITERIA}
    all_oof_coverage = []
    for fold_num, test_qids_list in enumerate(folds, start=1):
        test_qids = sorted(test_qids_list)
        test_set = set(test_qids)
        remaining = [qid for qid in shuffled if qid not in test_set]
        dev_count = min(max(1, args.dev_topics), len(remaining))
        # Rotate a development block through non-test topics. Held-out topics
        # do not supply labels to either model training or fusion calibration.
        offset = ((fold_num - 1) * dev_count) % len(remaining)
        dev_qids = [remaining[(offset + index) % len(remaining)] for index in range(dev_count)]
        dev_qids = sorted(dev_qids)
        train_qids = [qid for qid in remaining if qid not in set(dev_qids)]

        fold_file = args.output_dir / f"fold_{fold_num}_oof.json"
        cached = None
        if not args.no_resume and fold_file.is_file():
            try:
                cached = json.loads(fold_file.read_text(encoding="utf-8"))
            except Exception:
                cached = None
        if cached and cached.get("fingerprint") == model_fingerprint and cached.get("test_qids") == test_qids:
            log(f"Fold {fold_num}/{args.folds}: reusing saved held-out predictions")
            for criterion in CRITERIA:
                all_oof_scores[criterion].update(cached["scores"].get(criterion, {}))
            continue

        log(f"Fold {fold_num}/{args.folds}: train={len(train_qids)} topics, dev={len(dev_qids)}, test={len(test_qids)}")
        train_rows: Dict[str, List[dict]] = {}
        dev_rows: Dict[str, List[dict]] = {}
        train_max_grade = {criterion: max(
            (grade for qid in train_qids for grade in qrels[criterion].get(qid, {}).values() if grade > 0),
            default=1,
        ) for criterion in CRITERIA}

        def normalize_examples(topic_ids):
            output = {}
            for qid in topic_ids:
                rows = []
                for row in examples_by_qid.get(qid, []):
                    targets = [
                        min(1.0, max(0.0, grade) / max(1.0, train_max_grade[criterion]))
                        for criterion, grade in zip(CRITERIA, row["grades"])
                    ]
                    rows.append(dict(row, targets=targets))
                if rows:
                    output[qid] = rows
            return output

        train_rows = normalize_examples(train_qids)
        dev_rows = normalize_examples(dev_qids)
        score_rows_fn = fit_fold_model(train_rows, dev_rows, args, fold_num)
        eval_qids = sorted(set(dev_qids + test_qids))
        eval_neural = predict_candidates(score_rows_fn, candidates, topics, eval_qids)
        fusion = fit_fusion(dev_qids, candidates, eval_neural, qrels, train_max_grade, args)
        test_scores = score_with_fusion(candidates, eval_neural, test_qids, fusion)
        for criterion in CRITERIA:
            all_oof_scores[criterion].update(test_scores[criterion])

        fold_data = {
            "fingerprint": model_fingerprint,
            "test_qids": test_qids,
            "scores": test_scores,
        }
        fold_file.write_text(json.dumps(fold_data, separators=(",", ":")), encoding="utf-8")
        log(f"Fold {fold_num}: saved held-out predictions to {fold_file}")
        del score_rows_fn, eval_neural, fusion, train_rows, dev_rows
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for criterion in CRITERIA:
        run = candidate_run(candidates, all_oof_scores[criterion])
        metrics, topic_metrics = score_run(qrels[criterion], run)
        summary_rows.append({"criterion": criterion, "method": "Topic-held-out CV reranker", **metrics})
        per_topic_rows.extend({"criterion": criterion, "method": "Topic-held-out CV reranker", **row} for row in topic_metrics)
        run_path = args.output_dir / f"oof_{criterion}_run.txt"
        with open(run_path, "w", encoding="utf-8") as stream:
            for qid, rows in run.items():
                for rank, (pair, score) in enumerate(rows, start=1):
                    stream.write(f"{qid} PAIR {pair} {rank} {score:.8f} CV_PAIR_RERANKER\n")
        log(f"{criterion}: CV reranker nDCG@5={metrics['nDCG@5']:.6f}, nDCG@10={metrics['nDCG@10']:.6f}, MAP={metrics['MAP']:.6f}")

    for criterion, (tag, metrics) in paper_best.items():
        log(f"{criterion}: best INTSEG run {tag}, nDCG@5={metrics['nDCG@5']:.6f}, nDCG@10={metrics['nDCG@10']:.6f}, MAP={metrics['MAP']:.6f}")

    coverage = coverage_rows(qrels, candidates, topics)
    coverage_path = args.output_dir / "candidate_coverage.csv"
    with open(coverage_path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage[0].keys()))
        writer.writeheader()
        writer.writerows(coverage)
    for row in coverage:
        log(f"{row['criterion']}: candidate positive-pair recall={row['positive_pair_recall_micro']:.4f} micro, {row['positive_pair_recall_macro']:.4f} macro")

    summary_path = args.output_dir / "cv_comparison_summary.csv"
    summary_fields = ["criterion", "method", "nDCG@5", "nDCG@10", "MAP"]
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    topic_path = args.output_dir / "cv_per_topic_metrics.csv"
    with open(topic_path, "w", newline="", encoding="utf-8-sig") as stream:
        fields = ["criterion", "method", "qid", "nDCG@5", "nDCG@10", "MAP"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_topic_rows)

    notes = [
        "The reranker reads the saved proposed_pairs.csv; it does not repeat BM25 or full-corpus semantic retrieval.",
        "Training/evaluation is topic-level cross-validation: each reported topic's own qrels are excluded from that fold's model training and dev calibration.",
        "This is an exploratory cross-validation result on the Touché 2022 qrels, not an untouched official test result. A final paper claim needs independent held-out topics or the competition's official evaluation protocol.",
        "Candidate coverage measures positive judged pairs present in the saved proposed_pairs.csv. A reranker cannot recover a positive pair that the original candidate generator omitted.",
        "The model optimizes masked multi-task Smooth-L1 plus within-topic pairwise ranking loss for relevance, quality, and coherence.",
        "The pretrained MS MARCO relevance head is retained, with residual task outputs for quality and coherence.",
        "Development-only fusion uses neural score, saved candidate rank, pair coherence, and stance confidence. Sparse development labels fall back to saved rank; held-out test topic qrels are not used for fusion.",
        "Existing candidate pairs preserve the previous same-stance generation constraint. Touché qrels do not provide stance labels, so stance itself is not supervised.",
        "nDCG uses positive linear qrel gain (trec_eval style); MAP treats grades >= 1 as relevant.",
        "Each completed fold prediction is saved and reused on restart when input file metadata and key settings match.",
    ]
    (args.output_dir / "cv_notes.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    log(f"Saved comparison: {summary_path}")
    log(f"Saved per-topic scores: {topic_path}")
    log(f"Saved candidate coverage: {coverage_path}")
    log(f"All done in {(time.time() - start_time) / 60:.1f} minutes")
