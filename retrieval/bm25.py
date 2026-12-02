"""Build and query the disk-backed BM25 index."""

from __future__ import annotations



import time

from pathlib import Path

from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple



from ir_code.common import log

from ir_code.retrieval.inputs import iter_corpus_sentences



def build_bm25_index(corpus_path: Path, index_dir: Path) -> None:
    """Build a disk-backed Whoosh BM25 index without loading the corpus in RAM."""
    from whoosh import index
    from whoosh.fields import ID, Schema, TEXT
    from whoosh.analysis import StandardAnalyzer

    complete_marker = index_dir / "INDEX_COMPLETE"
    if complete_marker.exists() and index.exists_in(str(index_dir)):
        log(f"Reusing completed BM25 index at {index_dir}")
        return

    index_dir.mkdir(parents=True, exist_ok=True)
    schema = Schema(
        sid=ID(stored=True, unique=True),
        text=TEXT(stored=True, analyzer=StandardAnalyzer(stoplist=None), phrase=False),
    )
    ix = index.create_in(str(index_dir), schema)
    writer = ix.writer(limitmb=128, procs=1, multisegment=True)
    count = 0
    last_commit = time.time()
    for sid, text in iter_corpus_sentences(corpus_path):
        writer.update_document(sid=sid, text=text)
        count += 1
        if count % 100_000 == 0:
            writer.commit(merge=False)
            writer = ix.writer(limitmb=128, procs=1, multisegment=True)
            log(f"BM25 indexed {count:,} sentences")
            last_commit = time.time()
    writer.commit(merge=False)
    complete_marker.write_text(f"{count}\n", encoding="utf-8")
    log(f"BM25 index complete: {count:,} sentences; last interval {time.time()-last_commit:.1f}s")

def bm25_candidates(index_dir: Path, topics: Dict[str, str], top_k: int) -> Dict[str, List[dict]]:
    from whoosh import index
    from whoosh.qparser import QueryParser

    ix = index.open_dir(str(index_dir))
    results: Dict[str, List[dict]] = {}
    with ix.searcher() as searcher:
        parser = QueryParser("text", schema=ix.schema)
        for qid, query in topics.items():
            parsed = parser.parse(query)
            hits = searcher.search(parsed, limit=top_k)
            results[qid] = [
                {"sid": hit["sid"], "text": hit["text"], "bm25": float(hit.score),
                 "bm25_rank": rank}
                for rank, hit in enumerate(hits, start=1)
            ]
    return results
