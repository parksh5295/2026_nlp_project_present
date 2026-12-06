"""Gold (PDF-clip text) vs choice_layout on frozen image standins.

False positives (none→circled*) are the hard fail; misses are tolerable.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.choice_layout import detect_choice_layout  # noqa: E402
from csatgate.paths import resolve_image  # noqa: E402


def gold_fmt(t: str) -> str:
    if re.search(r"①.*②.*③.*④.*⑤", t, re.S):
        return "circled5"
    if re.search(r"①.*②.*③.*④", t, re.S):
        return "circled4"
    if re.search(r"\(a\).*\(b\).*\(c\)", t, re.S | re.I):
        return "latin4"
    return "none"


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "frozen_only_txt.jsonl"
    rows = [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    stand = [r for r in rows if r.get("only_txt_role") == "image_ocr_standin"]
    c: collections.Counter[tuple[str, str]] = collections.Counter()
    fps: list[str] = []
    misses: list[str] = []
    for i, r in enumerate(stand, 1):
        g = gold_fmt(r.get("text") or "")
        img = resolve_image(r)
        if img is None:
            p = "none"
        else:
            gray = cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2GRAY)
            p = detect_choice_layout(gray).fmt
        c[(g, p)] += 1
        if g == "none" and p.startswith("circled"):
            fps.append(f"{r['id']}:{p}")
        if g.startswith("circled") and p == "none":
            misses.append(r["id"])
        if i % 20 == 0:
            print(f"… {i}/{len(stand)}", flush=True)

    print("\n(gold, pred) counts:")
    for k, v in sorted(c.items(), key=str):
        print(f"  {k}: {v}")
    fp_n = sum(v for (g, p), v in c.items() if g == "none" and p.startswith("circled"))
    miss_n = sum(v for (g, p), v in c.items() if g.startswith("circled") and p == "none")
    lat_ok = c.get(("latin4", "latin4"), 0)
    print(f"\nFP none→circled*: {fp_n}  (threshold: ≤5)")
    print(f"miss circled→none: {miss_n}  (ok if ≤20)")
    print(f"latin4 hits: {lat_ok}")
    if fps:
        print("FP ids:", fps[:15])
    if misses:
        print("miss ids:", misses[:15])
    if fp_n > 5:
        print("FAIL: too many false positives — tighten detector")
        sys.exit(1)
    print("PASS: FP within budget")


if __name__ == "__main__":
    main()
