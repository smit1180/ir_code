# Touché Argument-Pair Retrieval

Code for Touché CLEF 2022 Task 1 argument-pair retrieval. The repository contains the organized implementation, Kaggle entry points, and one comparison CSV. The full corpus and pretrained model weights are external inputs and are not stored in this Git repository.

## Repository layout

```text
.
├── .gitignore
├── README.md
├── __init__.py
├── common.py                  # Shared logging and CSV setup
├── config.py                  # Model IDs and retrieval defaults
├── requirements.txt           # Python dependencies
├── retrieval/                 # First-stage retrieval and pair creation
│   ├── inputs.py              # Corpus, topic, and qrel discovery/parsing
│   ├── bm25.py                # BM25 index and lexical candidates
│   ├── semantic.py            # Full-corpus embedding retrieval
│   ├── fusion.py              # Reciprocal-rank fusion
│   ├── pair_scoring.py        # Relevance, stance, and pair scoring
│   ├── evaluation.py          # Run writing and ranking metrics
│   └── pipeline.py            # End-to-end retrieval pipeline
├── reranking/                 # Separate trained cross-validation reranker
│   ├── data.py                # Candidate and qrel loading
│   ├── model.py               # Multi-task reranker model
│   ├── fusion.py              # Development-fitted score fusion
│   ├── metrics.py             # nDCG, MAP, and candidate coverage
│   └── pipeline.py            # Topic-level cross-validation
├── scripts/
│   ├── run_retrieval.py       # Retrieval command-line entry point
│   ├── train_cv_reranker.py   # Reranker command-line entry point
│   └── evaluate_saved_runs.py # Re-evaluate saved runs without retrieval
└── results/
    └── cv_comparison_summary.csv
```

## Method at a glance

1. Retrieve up to 100 sentences per topic with BM25 and up to 100 with full-corpus semantic search.
2. Merge the candidate lists with reciprocal-rank fusion.
3. Score sentence relevance with a pretrained MS MARCO cross-encoder and predict query-conditioned support/oppose stance with a pretrained MNLI model.
4. Form same-stance sentence pairs, score pair coherence with MiniLM embeddings, and write a ranked Touché run and a readable pair CSV.

The retrieval pipeline uses pretrained models for inference; it does not fine-tune them. Its pair-score weights are fixed heuristics. The separate reranker starts from a pretrained MS MARCO model and trains task-specific outputs using the Touché relevance, quality, and coherence qrels in five topic-level CV folds.

## Required data

Place or attach the following under the input root (the scripts search subfolders recursively):

- args_processed.csv, the extracted Touché argument corpus. The expected corpus contains id and sentences columns.
- topics.xml, containing the task topics.
- The deduplicated 2022 relevance, quality, and coherence qrels. Relevance qrels are required by retrieval; all three are required by the CV reranker.
- Official INTSEG run files if you want run-file comparisons with nDCG@5, nDCG@10, and MAP.
- proposed_pairs.csv from the retrieval stage when running the reranker after a Kaggle restart.

Do not upload or commit the large compressed corpus archive when Kaggle can use the extracted args_processed.csv. Add the data as a Kaggle input. Internet access is needed on the first run to download pretrained model weights.

## Kaggle setup and commands

Attach this repository as a Kaggle input dataset and attach the Touché data separately. The examples assume the code dataset is mounted at /kaggle/input/ir_code; replace that prefix with the actual Kaggle dataset directory if its slug differs.

Install the project dependencies:

```bash
!pip install -r /kaggle/input/ir_code/requirements.txt
```

Run the full retrieval pipeline:

```bash
!python /kaggle/input/ir_code/scripts/run_retrieval.py --input-root /kaggle/input --output-dir /kaggle/working/touche_hybrid_output
```

Main retrieval outputs:

- proposed_run.txt: ranked six-column Touché run.
- proposed_pairs.csv: ranked sentence pairs and component scores; input to the second stage.
- comparison_summary.csv and per_topic_metrics.csv: metrics from the 2022 qrels found under the input root.
- comparison_notes.txt: evaluation details and year-comparison caveats.

Run the topic-held-out CV reranker using the saved candidate CSV:

```bash
!python /kaggle/input/ir_code/scripts/train_cv_reranker.py --input-root /kaggle/input --candidate-csv /kaggle/working/touche_hybrid_output/proposed_pairs.csv --output-dir /kaggle/working/touche_cv_reranker
```

The reranker does not rebuild the BM25 index or repeat semantic retrieval. It writes cv_comparison_summary.csv, cv_per_topic_metrics.csv, candidate_coverage.csv, fold predictions, and notes. If the Kaggle session restarts, attach the saved proposed_pairs.csv as an input and point --candidate-csv to that mounted file.

To change the run size or device, the retrieval entry point accepts --batch-size 64 and --cpu. By default it uses available CUDA devices; on Kaggle, select a GPU accelerator in notebook settings.

## Evaluation and interpretation

The ranking measures are nDCG@5, nDCG@10, and MAP, reported separately for relevance, quality, and coherence. These are ranking metrics, not classification accuracy.

results/cv_comparison_summary.csv records the supplied proposed-method and selected INTSEG comparison:

| Criterion | Method | nDCG@5 | nDCG@10 | MAP |
|---|---|---:|---:|---:|
| Relevance | Proposed method | 0.699353 | 0.460144 | 0.045483 |
| Relevance | INTSEG reference run | 0.684501 | 0.452738 | 0.043110 |
| Quality | Proposed method | 0.862301 | 0.602236 | 0.043562 |
| Quality | INTSEG reference run | 0.907571 | 0.596073 | 0.042596 |
| Coherence | Proposed method | 0.459986 | 0.283700 | 0.041330 |
| Coherence | INTSEG reference run | 0.436848 | 0.288606 | 0.043219 |

In this table, relevance is higher for the proposed method on all three measures. Quality and coherence are mixed. Treat these as the values recorded in the CSV; reproduce them from the corresponding saved run and matching qrels before presenting them as a verified result.

The paper's Table 2 reports Touché 2021 System 1 values (MAP 0.0329, nDCG@5 0.0428, nDCG@10 0.0417). Those values use a different task year and are not a direct comparison with the 2022 qrels. The official 2022 leaderboard references published in config.py provide nDCG@5 only; run files are needed to calculate all three metrics for a matched 2022 baseline.

The reranker's CV metrics are a separate experiment from the first-stage results. Each fold holds out its test topics from that fold's model training, but the folds reuse the same benchmark topics overall. Describe these as topic-level cross-validation results, not an untouched official test result.

## Reproducibility notes

- Keep the run file, qrel versions, and exact INTSEG run tag with any reported comparison.
- The retrieval pipeline writes its outputs to --output-dir; it does not need to be run again to evaluate an already saved run.
- The CV reranker can reuse completed fold predictions after interruption when its input metadata and settings match. Use --no-resume to recompute folds.
- Large corpora, extracted data, model caches, indexes, virtual environments, and temporary outputs are excluded by .gitignore.
