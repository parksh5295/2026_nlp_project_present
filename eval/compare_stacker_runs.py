"""Compare stacker pred CSVs (text vs image rows, gate vs lr, overlaps).

    python eval/compare_stacker_runs.py \\
      --preds models/stacker_acc970.pred.csv:A970 \\
              models/stacker_strong_text.pred.csv:B_strong \\
              models/stacker_img_surface.pred.csv:C_surface \\
      --items data/frozen_eval.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_pred(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def _load_items(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["id"])] = r
    return out


def _is_image(row: dict) -> bool:
    return (row.get("type") or "").lower() == "image"


def _stats(pred: dict[str, dict], items: dict[str, dict]) -> dict:
    rows = list(pred.values())
    n = len(rows)
    wrong = [r for r in rows if r["gold"] != r["pred"]]
    fn = [r for r in wrong if r["gold"] == "CSAT"]
    fp = [r for r in wrong if r["gold"] == "NONCSAT"]
    acc = 1.0 - len(wrong) / n if n else 0.0

    def bucket(rs: list[dict]) -> Counter:
        c: Counter = Counter()
        for r in rs:
            it = items.get(r["id"]) or {}
            kind = "image" if _is_image(it) else "text"
            c[f"{kind}/{r.get('mode')}"] += 1
            c[f"slot:{r.get('slot')}"] += 1
        return c

    return {
        "n": n,
        "acc": acc,
        "wrong": len(wrong),
        "fn": len(fn),
        "fp": len(fp),
        "modes": Counter(r.get("mode") for r in rows),
        "wrong_modes": Counter(r.get("mode") for r in wrong),
        "fn_detail": bucket(fn),
        "fp_detail": bucket(fp),
        "wrong_ids": {r["id"] for r in wrong},
        "fn_ids": {r["id"] for r in fn},
        "fp_ids": {r["id"] for r in fp},
        "rows": pred,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--preds",
        nargs="+",
        required=True,
        help="PATH or PATH:LABEL entries",
    )
    ap.add_argument("--items", type=Path, default=ROOT / "data" / "frozen_eval.jsonl")
    args = ap.parse_args()
    items = _load_items(args.items)

    runs: list[tuple[str, dict]] = []
    for spec in args.preds:
        if ":" in spec:
            path_s, label = spec.rsplit(":", 1)
        else:
            path_s, label = spec, Path(spec).stem
        path = Path(path_s)
        if not path.is_file():
            print(f"MISSING {path}", file=sys.stderr)
            continue
        runs.append((label, _stats(_load_pred(path), items)))

    if len(runs) < 1:
        raise SystemExit("no pred files")

    print("=== summary ===")
    print(f"{'run':<16} {'acc':>6} {'wrong':>5} {'FN':>3} {'FP':>3}  modes")
    for label, s in runs:
        print(
            f"{label:<16} {s['acc']:>6.3f} {s['wrong']:>5} {s['fn']:>3} {s['fp']:>3}  "
            f"{dict(s['modes'])}"
        )

    for label, s in runs:
        print(f"\n=== {label} wrong breakdown ===")
        print("  by mode:", dict(s["wrong_modes"]))
        print("  FN:", dict(s["fn_detail"]))
        print("  FP:", dict(s["fp_detail"]))

    if len(runs) >= 2:
        a_l, a = runs[0]
        b_l, b = runs[-1]
        print(f"\n=== delta {a_l} → {b_l} ===")
        fixed = a["wrong_ids"] - b["wrong_ids"]
        new_w = b["wrong_ids"] - a["wrong_ids"]
        print(f"  fixed ({len(fixed)}):", sorted(fixed))
        print(f"  new wrong ({len(new_w)}):", sorted(new_w))
        for iid in sorted(new_w):
            r = b["rows"][iid]
            it = items.get(iid) or {}
            print(
                f"    + {iid}  {'image' if _is_image(it) else 'text'}  "
                f"gold={r['gold']} pred={r['pred']} p={r['p_csat']} mode={r['mode']} "
                f"slot={r.get('slot')}"
            )
        for iid in sorted(fixed):
            r = a["rows"][iid]
            it = items.get(iid) or {}
            print(
                f"    - fixed {iid}  {'image' if _is_image(it) else 'text'}  "
                f"was gold={r['gold']} pred={r['pred']} mode={r['mode']}"
            )

    # Always dump latest run wrong list with image/text
    label, s = runs[-1]
    print(f"\n=== {label} full wrong list ===")
    for r in sorted(s["rows"].values(), key=lambda x: x["id"]):
        if r["gold"] == r["pred"]:
            continue
        it = items.get(r["id"]) or {}
        print(
            f"  {r['id']}  {'IMG' if _is_image(it) else 'TXT'}  "
            f"{r.get('slot')}  gold={r['gold']} pred={r['pred']}  "
            f"p={r['p_csat']}  mode={r['mode']}"
        )


if __name__ == "__main__":
    main()
