"""Fuse BM25 and semantic rankings with reciprocal rank fusion."""

from __future__ import annotations



from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple



def reciprocal_rank_fusion(
    lexical: Sequence[dict], semantic: Sequence[dict], k: int = 60
) -> List[dict]:
    pool: Dict[str, dict] = {}
    for source, score_name, rank_name in (
        (lexical, "bm25", "bm25_rank"),
        (semantic, "semantic", "semantic_rank"),
    ):
        for item in source:
            sid = item["sid"]
            if sid not in pool:
                pool[sid] = {"sid": sid, "text": item["text"], "bm25": 0.0,
                             "semantic": 0.0, "rrf": 0.0}
            pool[sid][score_name] = item.get(score_name, 0.0)
            pool[sid]["rrf"] += 1.0 / (k + int(item[rank_name]))
    return sorted(pool.values(), key=lambda x: x["rrf"], reverse=True)
