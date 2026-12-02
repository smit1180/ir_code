# Touché IR code

This folder contains the organized Touché CLEF 2022 Task 1 retrieval project. The full corpus and model weights are not included; attach the Touché data through Kaggle inputs.

## Main components

- retrieval/inputs.py: find and read the corpus and topics.
- retrieval/bm25.py and retrieval/semantic.py: lexical and dense retrieval.
- retrieval/fusion.py: combine retriever rankings.
- retrieval/pair_scoring.py: cross-encoder relevance, stance prediction, and same-stance pair construction.
- reranking/data.py, model.py, fusion.py, and pipeline.py: candidate preparation and topic-held-out CV reranker training/evaluation.
- scripts/: standalone retrieval, reranker, and saved-run evaluation entry points.
- results/: place selected small result files here.

## Kaggle setup

Attach the whole project repository as a Kaggle input dataset, along with the Touché corpus, topics, qrels, official runs, and—when running the second stage—the saved proposed_pairs.csv. The root launcher filenames are retained for compatibility with previous Kaggle commands.

Install dependencies with:

    pip install -r /kaggle/input/YOUR_CODE_DATASET/ir_code/requirements.txt

Run retrieval with:

    python /kaggle/input/YOUR_CODE_DATASET/kaggle_ir_end_to_end.py --input-root /kaggle/input

Then run the CV reranker with the saved candidate CSV:

    python /kaggle/input/YOUR_CODE_DATASET/kaggle_ir_train_cv_reranker_v2.py --input-root /kaggle/input --candidate-csv /kaggle/working/touche_recall_expanded/proposed_pairs.csv --output-dir /kaggle/working/touche_cv_reranker_v2

The reranker does not rebuild the BM25 index or repeat semantic retrieval. If the Kaggle session was restarted, attach the saved candidate CSV as an input or copy it back to /kaggle/working first.

## Reporting

Use the actual saved-order and topic-held-out CV rows in cv_comparison_summary.csv for system comparisons. Keep oracle ceilings separate and explicitly label them as qrels-informed diagnostics, not as results produced by the proposed model. The v1 reranker in legacy/ is archived; use v2.

Do not commit the multi-gigabyte corpus archives, extracted corpus, model caches, BM25 index, or temporary Kaggle outputs.

