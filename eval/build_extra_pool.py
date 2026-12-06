"""Build an extra TEXT training-candidate pool with leakage exclusions.

FREE: reads local files only, no API call. Nothing here is sent to FactChat.

Never used as candidates (excluded by id, text_fp, or doc_group):
  - frozen evaluation:  data/frozen_eval.jsonl, data/frozen_only_txt*.jsonl
  - holdout:            data/holdout_remainder.jsonl, data/holdouts/**
  - current stacker fit: data/train_sample_fit_v9.jsonl

Candidate sources: data/pool.jsonl, data/train_pool.jsonl, data/**/items.jsonl
(backups/ and holdouts/ are skipped).

Writes: --out (default data/extra_candidates_text.jsonl), text items only.
Image items are counted but not written (vision extraction is a separate step).

Usage:
    python eval/build_extra_pool.py
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.doc_group import annotate_rows  # noqa: E402

DATA = ROOT / "data"
EXCLUDE_FILES = [
    DATA / "frozen_eval.jsonl",
    DATA / "frozen_only_txt.jsonl",
    DATA / "frozen_only_txt_ocr.jsonl",
    DATA / "holdout_remainder.jsonl",
    DATA / "train_sample_fit_v9.jsonl",
]
EXCLUDE_DIRS = [DATA / "holdouts"]
SKIP_PARTS = {"backups", "holdouts"}
GOLDS = {"CSAT", "NONCSAT"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def collect_strings(obj: Any, out: set[str]) -> None:
    """Collect every string inside a JSON object (ids may be lists or dicts)."""
    if isinstance(obj, str):
        out.add(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.add(str(k))
            collect_strings(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_strings(v, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA / "extra_candidates_text.jsonl")
    args = ap.parse_args()

    # 1) exclusion keys
    ex_rows: list[dict[str, Any]] = []
    for p in EXCLUDE_FILES:
        if p.is_file():
            ex_rows += read_jsonl(p)
    annotate_rows(ex_rows)
    ex_ids = {str(r.get("id")) for r in ex_rows}
    for d in EXCLUDE_DIRS:
        for p in d.rglob("*.json"):
            collect_strings(json.loads(p.read_text(encoding="utf-8")), ex_ids)
    ex_fp = {r["text_fp"] for r in ex_rows if r.get("text_fp")}
    ex_doc = {r["doc_group"] for r in ex_rows if r.get("doc_group")}
    print(f"[exclude] rows={len(ex_rows)} ids={len(ex_ids)} text_fp={len(ex_fp)} doc_group={len(ex_doc)}")

    # 2) candidate sources
    src_paths = [DATA / "pool.jsonl", DATA / "train_pool.jsonl"]
    src_paths += [p for p in DATA.glob("**/items.jsonl") if not (SKIP_PARTS & set(p.parts))]
    rows: list[dict[str, Any]] = []
    for p in src_paths:
        if p.is_file():
            for r in read_jsonl(p):
                r["_src_file"] = str(p.relative_to(ROOT))
                rows.append(r)
    annotate_rows(rows)

    # 3) filter
    reasons: collections.Counter = collections.Counter()
    kept: list[dict[str, Any]] = []
    image_counts: collections.Counter = collections.Counter()
    seen_fp: set[str] = set()
    for r in rows:
        gold = str(r.get("gold") or "")
        if gold not in GOLDS:
            reasons["gold_not_csat_noncsat"] += 1
            continue
        if str(r.get("id")) in ex_ids:
            reasons["excluded_id"] += 1
            continue
        fp = r.get("text_fp")
        if fp in ex_fp:
            reasons["excluded_text_fp"] += 1
            continue
        if r.get("doc_group") in ex_doc:
            reasons["excluded_doc_group"] += 1
            continue
        text = str(r.get("text") or "").strip()
        if not text:
            image_counts[(r.get("group") or "?", gold)] += 1
            reasons["image_or_empty_text"] += 1
            continue
        if fp in seen_fp:
            reasons["duplicate_in_pool"] += 1
            continue
        seen_fp.add(fp)
        kept.append({
            "id": str(r["id"]),
            "text": text,
            "gold": gold,
            "source": r.get("source"),
            "group": r.get("group"),
            "domain": r.get("domain"),
            "doc_group": r.get("doc_group"),
            "text_fp": fp,
        })

    # 4) report + write
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[scan] source rows={len(rows)}")
    print("[excluded/skipped reasons]")
    for k, v in reasons.most_common():
        print(f"  {k:24s} {v}")
    print("[kept text candidates by group x gold]")
    cnt = collections.Counter((r["group"] or "?", r["gold"]) for r in kept)
    for (g, gold), v in sorted(cnt.items()):
        print(f"  {g:24s} {gold:8s} {v}")
    print(f"  total kept = {len(kept)}  -> {args.out}")
    print("[image items not written (need vision extraction)]")
    for (g, gold), v in sorted(image_counts.items()):
        print(f"  {g:24s} {gold:8s} {v}")


if __name__ == "__main__":
    main()
