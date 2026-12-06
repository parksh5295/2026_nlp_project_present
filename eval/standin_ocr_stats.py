"""OCR stand-in quality report for data/frozen_only_txt.jsonl (no FactChat)."""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "frozen_only_txt.jsonl"
    rows = [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    stand = [r for r in rows if r.get("only_txt_role") == "image_ocr_standin"]
    if not stand:
        raise SystemExit(f"no image_ocr_standin rows in {path}")
    L = [len(r.get("text") or "") for r in stand]
    circled = "①②③④⑤"
    print(f"n={len(L)} min={min(L)} median={st.median(L)} max={max(L)}")
    print(f"under 80: {sum(1 for x in L if x < 80)}")
    print(f"under 200: {sum(1 for x in L if x < 200)}")
    print(f"under 400: {sum(1 for x in L if x < 400)}")
    circ = sum(1 for r in stand if any(c in (r.get("text") or "") for c in circled))
    print(f"circled choice marks: {circ}/{len(stand)}")
    pat = re.compile(r"[①②③④⑤]|[1-5]\)|［[1-5]］|\([1-5]\)")
    mark = sum(1 for r in stand if pat.search(r.get("text") or ""))
    print(f"any choice-like mark: {mark}/{len(stand)}")
    print("--- shortest ---")
    for r in sorted(stand, key=lambda x: len(x.get("text") or ""))[:8]:
        t = r.get("text") or ""
        has = any(c in t for c in circled)
        print(
            f"{r['id']} gold={r['gold']} slot={r.get('frozen_slot')} "
            f"len={len(t)} circ={has}"
        )
        print(" ", repr(t[:120]))
    print(
        "circ by gold",
        Counter(
            (r["gold"], any(c in (r.get("text") or "") for c in circled))
            for r in stand
        ),
    )
    print(
        "circ by slot",
        Counter(
            (r.get("frozen_slot"), any(c in (r.get("text") or "") for c in circled))
            for r in stand
        ),
    )


if __name__ == "__main__":
    main()
