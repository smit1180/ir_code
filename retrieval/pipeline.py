"""Run the full BM25, semantic retrieval, stance-aware pairing, and evaluation pipeline."""

from __future__ import annotations



import argparse

import time

from pathlib import Path

from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple



from ir_code.common import log

from ir_code.config import BM25_TOP_K, CROSS_ENCODER_MODEL, EMBEDDING_MODEL, MAX_OUTPUT_PAIRS, SEMANTIC_TOP_K, STANCE_MODEL

from ir_code.retrieval.bm25 import bm25_candidates, build_bm25_index

from ir_code.retrieval.evaluation import find_intseg_runs, write_evaluation, write_pair_csv, write_run_file

from ir_code.retrieval.fusion import reciprocal_rank_fusion

from ir_code.retrieval.inputs import locate_input_files, read_topics

from ir_code.retrieval.pair_scoring import rank_sentence_pairs

from ir_code.retrieval.semantic import semantic_candidates



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"),
                        help="Kaggle input directory containing corpus, topics, qrels, optional runs")
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/touche_hybrid_output"))
    parser.add_argument("--paper-run", type=Path, default=None,
                        help="Optional INTSEG run file or folder; auto-discovery is used if omitted")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Sentence embedding batch size; lower to 32/64 if GPU memory is limited")
    parser.add_argument("--cpu", action="store_true", help="Force CPU (much slower)")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from transformers import pipeline

    start = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_root = args.input_root
    corpus_path, topics_path, qrel_paths = locate_input_files(input_root)
    topics = read_topics(topics_path)
    log(f"Corpus: {corpus_path} ({corpus_path.stat().st_size / (1024**3):.2f} GiB)")
    log(f"Topics: {len(topics)} from {topics_path}")
    for criterion, path in qrel_paths.items():
        log(f"{criterion} qrels: {path if path else 'not found'}")

    if args.cpu or not torch.cuda.is_available():
        gpu_devices = ["cpu"]
    else:
        gpu_devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    multi_gpu = len(gpu_devices) > 1
    log(f"Inference devices: {', '.join(gpu_devices)}; training: none (frozen pretrained models)")
    if multi_gpu:
        log("Using both GPUs for embedding and cross-encoder inference; stance models will run concurrently on both.")
    elif gpu_devices[0] == "cpu":
        log("No CUDA GPU detected; this full-corpus run will be much slower on CPU.")
    else:
        log("Only one GPU is visible. Select Kaggle's T4 x2 accelerator to use both GPUs.")

    index_dir = args.output_dir / "bm25_index"
    t0 = time.time()
    build_bm25_index(corpus_path, index_dir)
    lexical = bm25_candidates(index_dir, topics, BM25_TOP_K)
    log(f"BM25 stage completed in {(time.time()-t0)/60:.1f} min")

    embedding_pool = None
    cross_encoder_pool = None
    proposed: Dict[str, List[dict]] = {}
    try:
        log("Loading pretrained embedding model")
        embedding_model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu" if multi_gpu else gpu_devices[0],
        )
        if multi_gpu:
            embedding_pool = embedding_model.start_multi_process_pool(target_devices=gpu_devices)

        t0 = time.time()
        semantic = semantic_candidates(
            corpus_path, topics, SEMANTIC_TOP_K, embedding_model,
            embedding_pool, args.batch_size,
        )
        log(f"Full-corpus semantic retrieval completed in {(time.time()-t0)/60:.1f} min")

        log("Loading pretrained cross-encoder and query-conditioned stance model(s)")
        cross_encoder = CrossEncoder(
            CROSS_ENCODER_MODEL,
            device="cpu" if multi_gpu else gpu_devices[0],
        )
        if multi_gpu:
            cross_encoder_pool = cross_encoder.start_multi_process_pool(target_devices=gpu_devices)

        stance_classifiers = []
        for gpu in gpu_devices:
            pipeline_device = int(gpu.split(":")[1]) if gpu.startswith("cuda:") else -1
            stance_classifiers.append(pipeline(
                "zero-shot-classification", model=STANCE_MODEL,
                device=pipeline_device,
            ))

        t0 = time.time()
        for index_num, (qid, query) in enumerate(topics.items(), start=1):
            candidates = reciprocal_rank_fusion(lexical.get(qid, []), semantic.get(qid, []))
            proposed[qid] = rank_sentence_pairs(
                query, candidates, gpu_devices, cross_encoder, cross_encoder_pool,
                stance_classifiers, embedding_model, embedding_pool, MAX_OUTPUT_PAIRS,
            )
            if len(proposed[qid]) < 100:
                log(f"WARNING topic {qid}: produced only {len(proposed[qid])} pairs; task target is 100-1000")
            if index_num % 5 == 0 or index_num == len(topics):
                log(f"Reranked and paired {index_num}/{len(topics)} topics")
        log(f"Reranking, stance, and pair generation completed in {(time.time()-t0)/60:.1f} min")
    finally:
        if cross_encoder_pool is not None:
            cross_encoder.stop_multi_process_pool(cross_encoder_pool)
        if embedding_pool is not None:
            embedding_model.stop_multi_process_pool(embedding_pool)

    run_path = args.output_dir / "proposed_run.txt"
    pairs_path = args.output_dir / "proposed_pairs.csv"
    write_run_file(run_path, topics, proposed)
    write_pair_csv(pairs_path, topics, proposed)
    log(f"Saved Touché run: {run_path}")
    log(f"Saved readable pair results: {pairs_path}")

    paper_runs = find_intseg_runs(input_root, args.paper_run)
    if paper_runs:
        log(f"Found {len(paper_runs)} INTSEG run tag(s) for matched baseline evaluation")
    else:
        log("No INTSEG run file found. 2022 published nDCG@5 is included; exact 2022 MAP/nDCG@10 need the original run file.")
    write_evaluation(args.output_dir, topics, qrel_paths, proposed, paper_runs)
    log(f"All outputs are in {args.output_dir}; total elapsed {(time.time()-start)/3600:.2f} hours")
