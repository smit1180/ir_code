"""Load Touché candidates and qrels and prepare pair-level training examples."""

from __future__ import annotations



import ast

import csv

import gzip

import json

import random

import xml.etree.ElementTree as ET

from collections import defaultdict

from pathlib import Path

from typing import Dict, Iterable, List, Optional, Sequence, Tuple



from ir_code.common import log

from ir_code.config import CRITERIA



def open_text(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")

def discover_inputs(root: Path) -> Tuple[Path, Path, Dict[str, Path], Optional[Path]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {root}")
    all_paths = list(root.rglob("*"))
    files = [p for p in all_paths if p.is_file()]

    corpora = [p for p in files if p.name.lower() == "args_processed.csv"]
    if not corpora:
        corpora = [p for p in files if p.suffix.lower() == ".csv" and "args_processed" in p.name.lower()]
    if not corpora:
        raise FileNotFoundError("Could not find args_processed.csv under --input-root")
    corpus = max(corpora, key=lambda p: p.stat().st_size)

    topic_files = [p for p in files if p.name.lower() == "topics.xml"]
    if not topic_files:
        raise FileNotFoundError("Could not find topics.xml under --input-root")
    topics_path = topic_files[0]

    qrel_paths: Dict[str, Path] = {}
    for criterion in CRITERIA:
        choices = [
            p for p in files
            if criterion in p.name.lower() and "dedup" in p.name.lower()
            and ("qrel" in p.name.lower() or p.suffix.lower() in {".txt", ".gz"})
        ]
        if not choices:
            raise FileNotFoundError(f"Could not find the deduplicated {criterion} qrels under --input-root")
        qrel_paths[criterion] = choices[0]

    paper_dirs = [p for p in all_paths if p.is_dir() and "daario-naharis" in p.name.lower()]
    paper_dir = paper_dirs[0] if paper_dirs else None
    return corpus, topics_path, qrel_paths, paper_dir

def read_topics(path: Path) -> Dict[str, str]:
    root = ET.parse(path).getroot()
    topics: Dict[str, str] = {}
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1].lower() != "topic":
            continue
        fields = {
            child.tag.rsplit("}", 1)[-1].lower(): (child.text or "").strip()
            for child in list(node)
        }
        qid = fields.get("number") or fields.get("id")
        title = fields.get("title") or fields.get("query")
        if qid and title:
            topics[str(qid)] = title
    if not topics:
        raise ValueError(f"No topics found in {path}")
    return topics

def canonical_pair(value: str) -> str:
    parts = [part.strip() for part in str(value).split(",")]
    if len(parts) != 2 or not all(parts):
        return str(value).strip()
    return ",".join(sorted(parts))

def split_pair(value: str) -> Optional[Tuple[str, str]]:
    parts = [part.strip() for part in str(value).split(",")]
    if len(parts) != 2 or not all(parts):
        return None
    return tuple(sorted(parts))

def read_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    result: Dict[str, Dict[str, int]] = defaultdict(dict)
    with open_text(path) as stream:
        for line in stream:
            columns = line.split()
            if len(columns) < 4:
                continue
            try:
                grade = int(float(columns[3]))
            except ValueError:
                continue
            result[columns[0]][canonical_pair(columns[2])] = grade
    if not result:
        raise ValueError(f"No qrels parsed from {path}")
    return dict(result)

def parse_literal(value: str):
    value = (value or "").strip()
    if not value:
        return None
    try:
        return json.loads(value)
    except Exception:
        try:
            return ast.literal_eval(value)
        except Exception:
            return None

def extract_sentence_rows(row: dict) -> Iterable[Tuple[str, str]]:
    sentence_value = parse_literal(row.get("sentences", ""))
    if isinstance(sentence_value, dict):
        sentence_value = [sentence_value]
    if isinstance(sentence_value, (list, tuple)):
        for item in sentence_value:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("sent_id", item.get("id", ""))).strip()
            text = str(item.get("sent_text", item.get("text", ""))).strip()
            if sid and text:
                yield sid, text

def read_candidates(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Saved candidate file not found: {path}. Keep the previous Kaggle session's "
            "proposed_pairs.csv in /kaggle/working or attach it as a Kaggle input."
        )
    candidates: Dict[str, List[dict]] = defaultdict(list)
    text_by_sid: Dict[str, str] = {}
    seen = set()
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"qid", "pair", "text_a", "text_b"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Expected candidate CSV columns {sorted(required)}; got {reader.fieldnames}")
        for row in reader:
            qid = str(row.get("qid", "")).strip()
            pair = canonical_pair(row.get("pair", ""))
            ids = split_pair(pair)
            text_a, text_b = str(row.get("text_a", "")).strip(), str(row.get("text_b", "")).strip()
            if not qid or not ids or not text_a or not text_b or (qid, pair) in seen:
                continue
            seen.add((qid, pair))
            sid_a = str(row.get("sentence_a", ids[0])).strip() or ids[0]
            sid_b = str(row.get("sentence_b", ids[1])).strip() or ids[1]
            text_by_sid[sid_a] = text_a
            text_by_sid[sid_b] = text_b
            try:
                rank = int(float(row.get("rank", len(candidates[qid]) + 1)))
            except (TypeError, ValueError):
                rank = len(candidates[qid]) + 1
            try:
                old_score = float(row.get("score", 0.0))
            except (TypeError, ValueError):
                old_score = 0.0
            try:
                coherence = float(row.get("pair_coherence", 0.0))
            except (TypeError, ValueError):
                coherence = 0.0
            try:
                stance_conf = float(row.get("stance_confidence", 0.0))
            except (TypeError, ValueError):
                stance_conf = 0.0
            candidates[qid].append({
                "qid": qid, "pair": pair, "text_a": text_a, "text_b": text_b,
                "sentence_a": sid_a, "sentence_b": sid_b, "rank": rank,
                "old_score": old_score, "coherence": coherence,
                "stance_confidence": stance_conf, "stance": str(row.get("stance", "PAIR")),
            })
    for qid in candidates:
        candidates[qid].sort(key=lambda row: row["rank"])
    return dict(candidates), text_by_sid

def lookup_missing_texts(corpus: Path, needed_ids: set, text_by_sid: dict) -> int:
    missing = needed_ids - set(text_by_sid)
    if not missing:
        log("All qrel sentence texts were available in the saved candidate CSV; skipping corpus scan")
        return 0
    log(f"Scanning corpus once to look up {len(missing):,} qrel sentence IDs")
    found = 0
    with open(corpus, "r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "sentences" not in reader.fieldnames:
            raise ValueError(f"Corpus CSV has no 'sentences' column: {reader.fieldnames}")
        for row in reader:
            for sid, text in extract_sentence_rows(row):
                if sid in missing:
                    text_by_sid[sid] = text
                    missing.remove(sid)
                    found += 1
            if not missing:
                break
    log(f"Corpus lookup found {found:,}; {len(missing):,} sentence IDs remain unavailable")
    return len(missing)

def merge_qrels(qrels: Dict[str, Dict[str, Dict[str, int]]]):
    merged: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for criterion_index, criterion in enumerate(CRITERIA):
        for qid, judgments in qrels[criterion].items():
            for pair, grade in judgments.items():
                entry = merged[qid].setdefault(pair, {"grades": [0.0] * len(CRITERIA), "mask": [False] * len(CRITERIA)})
                entry["grades"][criterion_index] = max(0.0, float(grade))
                entry["mask"][criterion_index] = True
    return dict(merged)

def ids_needed(merged) -> set:
    needed = set()
    for by_pair in merged.values():
        for pair in by_pair:
            ids = split_pair(pair)
            if ids:
                needed.update(ids)
    return needed

def build_examples(merged, topics, text_by_sid):
    examples_by_qid: Dict[str, List[dict]] = {}
    missing = 0
    for qid, by_pair in merged.items():
        if qid not in topics:
            continue
        rows = []
        for pair, values in by_pair.items():
            ids = split_pair(pair)
            if not ids or ids[0] not in text_by_sid or ids[1] not in text_by_sid:
                missing += 1
                continue
            rows.append({
                "qid": qid, "pair": pair, "query": topics[qid],
                "text_a": text_by_sid[ids[0]], "text_b": text_by_sid[ids[1]],
                "grades": values["grades"], "mask": values["mask"],
            })
        if rows:
            examples_by_qid[qid] = rows
    log(f"Built {sum(map(len, examples_by_qid.values())):,} judged pair examples; skipped {missing:,} with missing text")
    return examples_by_qid

def sample_topic_rows(rows: List[dict], limit: int, rng: random.Random) -> List[dict]:
    if len(rows) <= limit:
        return list(rows)
    is_positive = lambda r: any(mask and grade > 0 for grade, mask in zip(r["grades"], r["mask"]))
    positives = [r for r in rows if is_positive(r)]
    negatives = [r for r in rows if not is_positive(r)]
    if len(positives) >= limit:
        return rng.sample(positives, limit)
    return positives + rng.sample(negatives, min(len(negatives), limit - len(positives)))

def format_pair_text(row: dict) -> str:
    return f"Sentence A: {row['text_a']} Sentence B: {row['text_b']}"
