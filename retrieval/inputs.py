"""Discover Touché input files and parse corpus sentences and topics."""

from __future__ import annotations



import ast

import csv

import gzip

import json

from pathlib import Path

from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import xml.etree.ElementTree as ET



from ir_code.common import log



def locate_input_files(input_root: Path) -> Tuple[Path, Path, Dict[str, Optional[Path]]]:
    if not input_root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_root}")

    files = [p for p in input_root.rglob("*") if p.is_file()]
    corpus_candidates = [p for p in files if p.name.lower() == "args_processed.csv"]
    if not corpus_candidates:
        corpus_candidates = [
            p for p in files
            if p.suffix.lower() == ".csv" and "args_processed" in p.name.lower()
        ]
    if not corpus_candidates:
        raise FileNotFoundError(
            "Could not find args_processed.csv. Attach/extract the Touché corpus "
            "under the Kaggle input directory."
        )
    corpus = max(corpus_candidates, key=lambda p: p.stat().st_size)

    topic_candidates = [p for p in files if p.name.lower() == "topics.xml"]
    if not topic_candidates:
        raise FileNotFoundError("Could not find topics.xml under the input directory.")
    topics_path = topic_candidates[0]

    qrels: Dict[str, Optional[Path]] = {}
    for criterion in ("relevance", "quality", "coherence"):
        candidates = [
            p for p in files
            if criterion in p.name.lower()
            and "dedup" in p.name.lower()
            and ("qrel" in p.name.lower() or p.suffix.lower() in {".txt", ".gz"})
        ]
        qrels[criterion] = candidates[0] if candidates else None

    if qrels["relevance"] is None:
        raise FileNotFoundError(
            "Could not find the 2022 relevance-dedup qrels. Add the official "
            "touche-task1-2022-relevance-dedup.qrels file."
        )
    return corpus, topics_path, qrels

def read_text_file(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")

def read_topics(path: Path) -> Dict[str, str]:
    root = ET.parse(path).getroot()
    topics: Dict[str, str] = {}
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1].lower() != "topic":
            continue
        fields = {}
        for child in list(node):
            fields[child.tag.rsplit("}", 1)[-1].lower()] = (child.text or "").strip()
        qid = fields.get("number") or fields.get("id")
        title = fields.get("title") or fields.get("query")
        if qid and title:
            topics[str(qid)] = title
    if not topics:
        raise ValueError(f"No <topic><number>/<title> entries found in {path}")
    return topics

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

def extract_sentence_rows(row: dict) -> Iterator[Tuple[str, str]]:
    """Yield original sentence IDs and texts from the args.me CSV record."""
    sent_value = parse_literal(row.get("sentences", ""))
    if isinstance(sent_value, dict):
        sent_value = [sent_value]
    if isinstance(sent_value, (list, tuple)):
        for item in sent_value:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("sent_id", item.get("id", ""))).strip()
            text = str(item.get("sent_text", item.get("text", ""))).strip()
            if sid and text:
                yield sid, text
        return

    # Defensive fallback for malformed/missing 'sentences' values. The normal
    # Touché corpus has the official sentence IDs in the 'sentences' column.
    doc_id = str(row.get("id", "")).strip()
    if not doc_id:
        return
    premises = parse_literal(row.get("premises", ""))
    if isinstance(premises, (list, tuple)):
        for i, item in enumerate(premises, start=1):
            if isinstance(item, dict):
                text = str(item.get("text", "")).strip()
                if text:
                    yield f"{doc_id}__PREMISE__{i}", text
    conclusion = str(row.get("conclusion", "")).strip()
    if len(conclusion.split()) >= 2:
        yield f"{doc_id}__CONC__1", conclusion

def iter_corpus_sentences(corpus_path: Path) -> Iterator[Tuple[str, str]]:
    log(f"Reading corpus sentences from {corpus_path}")
    with open(corpus_path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "sentences"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"Expected CSV columns including {sorted(required)}; got {reader.fieldnames}"
            )
        for row in reader:
            yield from extract_sentence_rows(row)
