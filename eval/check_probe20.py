"""Validate probe20 extract cache (choice_format + CSAT-en vs civil diff).

    python eval/check_probe20.py \\
        --cache .factchat_cache/extracts_probe20_v2.jsonl \\
        --devset data/frozen_eval.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.extract import parse_extract, _implied_choice_count  # noqa: E402

COMPARE = [
    "language", "script_mix", "subject", "subject_detail", "choice_format",
    "choice_count", "choice_raw", "point_label", "stem_pattern",
    "has_bogi", "has_passage", "passage_length_chars",
    "has_table_or_figure", "has_formula_heavy", "max_education_level",
    "likely_exam_family", "required_concepts", "required_concepts_outside_hs",
]


def _load_cache(path: Path) -> list[dict]:
    """Last row wins per id (vision re-cache appends after OCR rows)."""
    by_id: dict[str, dict] = {}
    order: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        iid = str(row.get("id") or row.get("text_key") or len(by_id))
        if iid not in by_id:
            order.append(iid)
        by_id[iid] = row
    return [by_id[i] for i in order]


def _bundle(row: dict):
    return parse_extract(row.get("extract") or {})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache",
        default=str(ROOT / ".factchat_cache" / "extracts_probe20_v2.jsonl"),
    )
    ap.add_argument("--devset", default=str(ROOT / "data" / "frozen_eval.jsonl"))
    args = ap.parse_args()

    cache_path = Path(args.cache)
    if not cache_path.is_file():
        print(f"missing cache: {cache_path}", file=sys.stderr)
        raise SystemExit(1)

    rows = _load_cache(cache_path)
    print(f"cache n={len(rows)}  path={cache_path}")

    # --- 1) choice_format contradictions ---
    raw_bad = []
    after_bad = []
    for r in rows:
        ex = r.get("extract") or {}
        fmt = str(ex.get("choice_format") or "")
        try:
            cnt = int(ex.get("choice_count"))
        except (TypeError, ValueError):
            cnt = None
        if ("①~⑤" in fmt or fmt == "①~⑤") and cnt == 4:
            raw_bad.append((r.get("id"), fmt, cnt, r.get("gold")))
        b = _bundle(r)
        implied = _implied_choice_count(b.choice_format)
        if implied is not None and b.choice_count and implied != b.choice_count:
            after_bad.append((r.get("id"), b.choice_format, b.choice_count))

    print("\n== choice_format ==")
    print(f"RAW model ①~⑤ + count=4: {len(raw_bad)}")
    for x in raw_bad:
        print(" ", x)
    print(f"AFTER parse reconcile mismatches: {len(after_bad)}")
    for x in after_bad:
        print(" ", x)
    if not raw_bad and not after_bad:
        print("OK — 0 contradictions")

    # --- 2) per-row snapshot ---
    print("\n== rows ==")
    for r in rows:
        b = _bundle(r)
        layer = r.get("probe_layer") or ""
        sent = r.get("sent_as") or "?"
        pt = (r.get("usage") or {}).get("prompt_tokens")
        print(
            f"{r.get('id'):40} gold={r.get('gold') or '?':8} "
            f"sent={sent:6} pt={pt} "
            f"layer={layer:14} fmt={b.choice_format:8} n={b.choice_count} "
            f"subj={b.subject} lvl={b.max_education_level} "
            f"fam={b.likely_exam_family} raw={b.choice_raw!r}"
        )

    imgs = [r for r in rows if r.get("type") == "image" or "img" in str(r.get("id"))]
    if imgs:
        print("\n== image rows ==")
        for r in imgs:
            b = _bundle(r)
            pt = (r.get("usage") or {}).get("prompt_tokens")
            print(
                f"  {r.get('id')} sent_as={r.get('sent_as')} "
                f"prompt_tokens={pt} fmt={b.choice_format} n={b.choice_count} "
                f"table={b.has_table_or_figure} formula={b.has_formula_heavy}"
            )
        vision_ok = all(r.get("sent_as") == "vision" for r in imgs)
        big = [r for r in imgs if ((r.get("usage") or {}).get("prompt_tokens") or 0) >= 3000]
        print(f"vision sent_as all: {vision_ok}  prompt>=3000: {len(big)}/{len(imgs)}")

    # --- 3) CSAT English vs civil English ---
    en_csat = []
    en_civil = []
    for r in rows:
        b = _bundle(r)
        iid = str(r.get("id") or "")
        layer = str(r.get("probe_layer") or "")
        if layer == "kice_en_text" or (
            "영어" in iid and str(r.get("gold")) == "CSAT"
        ):
            en_csat.append((r, b))
        if layer == "civil_text" or iid.startswith("gongmuwon_"):
            en_civil.append((r, b))

    print(f"\n== boundary pair: kice_en={len(en_csat)} civil={len(en_civil)} ==")
    if en_csat and en_civil:
        # field histograms
        for name, group in (("CSAT-en", en_csat), ("civil", en_civil)):
            print(f"\n-- {name} --")
            for field in (
                "choice_format", "choice_count", "language", "subject",
                "max_education_level", "point_label", "stem_pattern",
                "likely_exam_family",
            ):
                c = Counter(getattr(b, field) for _, b in group)
                print(f"  {field}: {dict(c)}")

        # pairwise diffs (first of each)
        print("\n-- pairwise diffs (each CSAT-en × each civil) — differing fields --")
        for i, (r1, b1) in enumerate(en_csat):
            for j, (r2, b2) in enumerate(en_civil):
                diffs = []
                for f in COMPARE:
                    v1 = getattr(b1, f, None)
                    v2 = getattr(b2, f, None)
                    if v1 != v2:
                        diffs.append(f)
                print(
                    f"  {r1.get('id')} vs {r2.get('id')}: "
                    f"{diffs or ['(identical on COMPARE)']}"
                )

        # which fields always differ CSAT-en vs civil
        always = None
        never = set(COMPARE)
        for _, b1 in en_csat:
            for _, b2 in en_civil:
                diff = {
                    f for f in COMPARE
                    if getattr(b1, f, None) != getattr(b2, f, None)
                }
                always = diff if always is None else (always & diff)
                never -= diff
        print("\nfields that ALWAYS differ CSAT-en vs civil:", sorted(always or []))
        print("fields that NEVER differ:", sorted(never))

    # exit code: fail if raw ①~⑤/4 still present (schema not fixed in practice)
    if raw_bad:
        print("\nFAIL: model still emits ①~⑤ with count=4", file=sys.stderr)
        raise SystemExit(2)
    print("\nPASS")


if __name__ == "__main__":
    main()
