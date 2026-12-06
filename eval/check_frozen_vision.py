"""Audit frozen vision extract cache before merging with text cache.

    python eval/check_frozen_vision.py \\
      --cache .factchat_cache/extracts_frozen_vision_v4.jsonl \\
      --items data/frozen_eval.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_last(path: Path) -> dict[str, dict]:
    by: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        iid = str(row.get("id") or "")
        if iid:
            by[iid] = row
    return by


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cache",
        type=Path,
        default=ROOT / ".factchat_cache" / "extracts_frozen_vision_v4.jsonl",
    )
    ap.add_argument("--items", type=Path, default=ROOT / "data" / "frozen_eval.jsonl")
    args = ap.parse_args()
    if not args.cache.is_file():
        raise SystemExit(f"missing {args.cache}")

    items = [
        json.loads(l)
        for l in args.items.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    img_ids = {
        str(r["id"])
        for r in items
        if (r.get("type") or "").lower() == "image" or r.get("image_path")
    }
    by = _load_last(args.cache)
    rows = list(by.values())

    print(f"cache unique ids={len(by)}  rows_on_disk_lastwins")
    print(f"frozen image ids={len(img_ids)}  coverage={len(img_ids & by.keys())}/{len(img_ids)}")
    missing = sorted(img_ids - by.keys())
    extra = sorted(by.keys() - img_ids)
    if missing:
        print(f"MISSING ({len(missing)}): {missing[:8]}{'...' if len(missing) > 8 else ''}")
    if extra:
        print(f"EXTRA ({len(extra)}): {extra[:8]}")

    sent = Counter(r.get("sent_as") for r in rows)
    fmt = Counter((r.get("extract") or {}).get("choice_format") for r in rows)
    level = Counter((r.get("extract") or {}).get("max_education_level") for r in rows)
    subj = Counter((r.get("extract") or {}).get("subject") for r in rows)
    gold = Counter(r.get("gold") for r in rows)
    print(f"sent_as={dict(sent)}")
    print(f"gold={dict(gold)}")
    print(f"choice_format={dict(fmt)}")
    print(f"max_education_level={dict(level)}")
    print(f"subject top={subj.most_common(8)}")

    # Soft quality flags (not hard fails — blank crops exist).
    none_fmt = [
        r for r in rows
        if (r.get("extract") or {}).get("choice_format") in ("없음", None, "")
    ]
    weak = [
        r for r in rows
        if (r.get("extract") or {}).get("max_education_level") in ("중학", "기타", None)
        and (r.get("extract") or {}).get("choice_format") in ("없음", None, "")
    ]
    print(f"fmt=없음: {len(none_fmt)}/{len(rows)}")
    print(f"weak (없음+중학/기타): {len(weak)}/{len(rows)}")
    if weak:
        print("  examples:")
        for r in weak[:10]:
            e = r.get("extract") or {}
            print(
                f"    {r.get('id')} gold={r.get('gold')} "
                f"subj={e.get('subject')} lvl={e.get('max_education_level')} "
                f"qn={e.get('question_number')}"
            )

    pts = [
        int((r.get("usage") or {}).get("prompt_tokens") or 0)
        for r in rows
    ]
    if pts:
        print(
            f"usage.prompt_tokens: min={min(pts)} max={max(pts)} "
            f"mode≈{Counter(pts).most_common(1)[0]}"
        )
        if max(pts) == min(pts):
            print(
                "NOTE: prompt_tokens identical across rows → API under-count; "
                "bill-est uplift may be missing if server code not synced."
            )

    ok = (
        len(img_ids & by.keys()) == len(img_ids)
        and sent.get("vision", 0) == len(rows)
        and not extra
    )
    # Allow some 없음 (blank crops); fail if >40% look empty+weak.
    if len(rows) and len(weak) / len(rows) > 0.40:
        ok = False
        print("FAIL: >40% weak extracts — inspect images / payload")
    print("PASS" if ok else "REVIEW")
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
