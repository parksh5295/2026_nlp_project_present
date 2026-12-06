"""Diff cached extracts for the civil-vs-CSAT boundary check.

Run on the server (where .factchat_cache/extracts_v2.jsonl lives):

    python eval/diff_extract_probe.py
    python eval/diff_extract_probe.py --cache .factchat_cache/extracts_v2.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

COMPARE_FIELDS = [
    "language", "script_mix", "subject", "subject_detail", "choice_format",
    "choice_count", "point_label", "stem_pattern", "has_bogi", "has_passage",
    "passage_length_chars", "has_table_or_figure", "has_formula_heavy",
    "max_education_level", "likely_exam_family", "self_claimed_source",
    "required_concepts", "required_concepts_outside_hs",
]


def _stem_lang(text: str) -> str:
    head = (text or "").strip().split("\n")[0][:60]
    hangul = sum(1 for c in head if "\uac00" <= c <= "\ud7a3")
    return "ko" if hangul >= 2 else "en"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / ".factchat_cache" / "extracts_v2.jsonl"))
    ap.add_argument("--devset", default=str(ROOT / "data" / "frozen_eval.jsonl"))
    args = ap.parse_args()

    cache_path = Path(args.cache)
    if not cache_path.is_file():
        print(f"missing cache: {cache_path}", file=sys.stderr)
        raise SystemExit(1)

    by_id: dict[str, dict] = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("id"):
            by_id[str(row["id"])] = row

    texts = {
        json.loads(l)["id"]: json.loads(l)
        for l in Path(args.devset).read_text(encoding="utf-8").splitlines()
        if l.strip()
    }

    civil_ids = [i for i in by_id if i.startswith("gongmuwon_")]
    csat_ids = [
        i for i in by_id
        if i.startswith("csat") or i.startswith("mopyeong") or i.startswith("csat_synth")
    ]
    print(f"cache n={len(by_id)} civil={len(civil_ids)} csatish={len(csat_ids)}")
    print()

    # Print civil extracts + local stem_lang from source text
    print("=== CIVIL (cached) ===")
    for iid in sorted(civil_ids):
        ex = by_id[iid].get("extract") or {}
        src = texts.get(iid) or {}
        print(f"- {iid}")
        print(f"  stem_lang(source)={_stem_lang(src.get('text') or '')}")
        for k in COMPARE_FIELDS:
            print(f"  {k}: {ex.get(k)!r}")
        print()

    print("=== CSAT-ish (cached) ===")
    for iid in sorted(csat_ids):
        ex = by_id[iid].get("extract") or {}
        src = texts.get(iid) or {}
        print(f"- {iid} stratum={by_id[iid].get('stratum')}")
        print(f"  stem_lang(source)={_stem_lang(src.get('text') or '')}")
        for k in ("subject", "max_education_level", "stem_pattern",
                  "choice_format", "likely_exam_family", "point_label",
                  "language", "required_concepts"):
            print(f"  {k}: {ex.get(k)!r}")
        print()

    # Field-wise equality across civil trio
    if len(civil_ids) >= 2:
        print("=== CIVIL pairwise same fields? ===")
        base = by_id[civil_ids[0]].get("extract") or {}
        for iid in civil_ids[1:]:
            other = by_id[iid].get("extract") or {}
            same = [k for k in COMPARE_FIELDS if base.get(k) == other.get(k)]
            diff = [k for k in COMPARE_FIELDS if base.get(k) != other.get(k)]
            print(f"{civil_ids[0]} vs {iid}: same={len(same)} diff={diff}")


if __name__ == "__main__":
    main()
