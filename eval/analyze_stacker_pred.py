"""Analyze models/stacker.pred.csv × frozen_only_txt (no FactChat).

Order recommended by error analysis:
  (3) FN p_csat distribution  → threshold fix?
  (2) feature × accuracy on CSAT standins
  (4) gate vs lr correctness
  (1) list wrong rows with PUA / choice / length flags

    python eval/analyze_stacker_pred.py
    python eval/analyze_stacker_pred.py --pred models/stacker.pred.csv \\
        --items data/frozen_only_txt.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUA = re.compile(r"[\ue000-\uf8ff]")
CIRCLED = "①②③④⑤"


def _load_items(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["id"])] = row
    return out


def _load_pred(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", type=Path, default=ROOT / "models" / "stacker.pred.csv")
    ap.add_argument(
        "--items", type=Path, default=ROOT / "data" / "frozen_only_txt.jsonl",
    )
    args = ap.parse_args()
    if not args.pred.is_file():
        raise SystemExit(
            f"missing {args.pred} — re-run fit_eval_stacker_cached.py "
            f"(writes --out-pred)"
        )

    items = _load_items(args.items)
    rows = _load_pred(args.pred)
    print(f"pred n={len(rows)}  items={len(items)}", file=sys.stderr)

    # --- (3) FN probability distribution ---
    fn = [
        float(r["p_csat"])
        for r in rows
        if r["gold"] == "CSAT" and r["pred"] == "NONCSAT"
    ]
    fp = [
        float(r["p_csat"])
        for r in rows
        if r["gold"] == "NONCSAT" and r["pred"] == "CSAT"
    ]
    print("\n=== (3) FN / FP p_csat ===")
    print(f"FN n={len(fn)} sorted={sorted(round(x, 2) for x in fn)}")
    print(f"FP n={len(fp)} sorted={sorted(round(x, 2) for x in fp)}")
    near = sum(1 for x in fn if 0.40 <= x < 0.50)
    print(f"FN in [0.40,0.50): {near}/{len(fn)}")

    # --- (2) CSAT standin feature × acc ---
    print("\n=== (2) CSAT image_ocr_standin feature × acc ===")
    stand = [
        r for r in rows
        if r.get("role") == "image_ocr_standin" and r["gold"] == "CSAT"
    ]
    acc: dict[tuple[str, bool], list[int]] = defaultdict(lambda: [0, 0])
    for r in stand:
        t = (items.get(r["id"]) or {}).get("text") or ""
        flags = (
            ("PUA", bool(PUA.search(t))),
            ("선택지없음", not any(c in t for c in CIRCLED)),
            ("150자미만", len(t) < 150),
        )
        ok = r["gold"] == r["pred"]
        for name, v in flags:
            acc[(name, v)][1] += 1
            acc[(name, v)][0] += int(ok)
    for k in sorted(acc):
        c, n = acc[k]
        pct = (c / n) if n else 0.0
        print(f"  {k}: {c}/{n} ({pct:.0%})")

    # --- (4) gate vs lr ---
    print("\n=== (4) mode × correct ===")
    c = Counter((r["mode"], r["gold"] == r["pred"]) for r in rows)
    for (mode, ok), n in sorted(c.items()):
        print(f"  mode={mode!r} correct={ok}: {n}")

    # --- (1) wrong rows ---
    print("\n=== (1) wrong rows ===")
    wrong = [r for r in rows if r["gold"] != r["pred"]]
    print(f"틀린: {len(wrong)}")
    for r in wrong:
        m = items.get(r["id"]) or {}
        t = m.get("text") or ""
        flags = []
        if PUA.search(t):
            flags.append("PUA")
        if not any(c in t for c in CIRCLED):
            flags.append("선택지X")
        if len(t) < 150:
            flags.append("짧음")
        print(
            f"  {r['id']}  {r.get('slot')}  {r.get('role')}  "
            f"gold={r['gold']} pred={r['pred']}  p={r['p_csat']}  "
            f"mode={r['mode']}  |{' '.join(flags) if flags else '—'}|  "
            f"len={len(t)}"
        )


if __name__ == "__main__":
    main()
