"""Year-transfer ablation for the §5.5 source-selection assumption.

Zero paid calls. Filters CSAT-KICE rows in the train sample by year, keeps all
NONCSAT rows, fits a stacker from extract caches, evaluates on frozen.

    python eval/year_transfer_ablation.py \\
      --train-items data/train_sample_300.jsonl \\
      --train-cache .factchat_cache/extracts_train_T3V6.jsonl \\
      --eval-items data/frozen_eval.jsonl \\
      --eval-cache .factchat_cache/extracts_frozen_v14.jsonl \\
      --csat-years 2022 \\
      --out-dir /tmp/year_ablation/y2022

Requires a train extract cache (T3V6 locally; v3 name in older docs may be absent).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _kice_year(row: dict) -> str | None:
    src = str(row.get("source") or "")
    m = re.search(r"kice[_-]?(20[0-2][0-9])", src)
    return m.group(1) if m else None


def _is_csat_kice(row: dict) -> bool:
    if row.get("gold") != "CSAT":
        return False
    src = str(row.get("source") or "")
    return "kice" in src.lower() or _kice_year(row) is not None


def filter_train(items: list[dict], years: set[str] | None) -> list[dict]:
    """Keep NONCSAT always; keep CSAT-KICE only if year in years (or all if None)."""
    out = []
    for it in items:
        if it.get("gold") != "CSAT":
            out.append(it)
            continue
        if not _is_csat_kice(it):
            # synthetic / other CSAT — keep (rare in train_sample)
            out.append(it)
            continue
        y = _kice_year(it)
        if years is None or (y is not None and y in years):
            out.append(it)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-items", type=Path, required=True)
    ap.add_argument("--train-cache", type=Path, required=True)
    ap.add_argument("--eval-items", type=Path, required=True)
    ap.add_argument("--eval-cache", type=Path, required=True)
    ap.add_argument(
        "--csat-years",
        default="all",
        help="comma years for CSAT-KICE keep, or 'all'",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    items = [
        json.loads(l)
        for l in args.train_items.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if args.csat_years.strip().lower() == "all":
        years = None
        label = "all"
    else:
        years = {y.strip() for y in args.csat_years.split(",") if y.strip()}
        label = "+".join(sorted(years))
    filtered = filter_train(items, years)
    n_csat = sum(1 for r in filtered if r.get("gold") == "CSAT")
    n_non = sum(1 for r in filtered if r.get("gold") == "NONCSAT")
    print(
        f"[filter] csat_years={label} kept={len(filtered)} "
        f"CSAT={n_csat} NONCSAT={n_non} (from {len(items)})",
        file=sys.stderr,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    filtered_path = args.out_dir / f"train_csat_{label}.jsonl"
    with filtered_path.open("w", encoding="utf-8") as f:
        for r in filtered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_model = args.out_dir / f"stacker_{label}.joblib"
    out_pred = args.out_dir / f"stacker_{label}.pred.csv"
    cmd = [
        sys.executable,
        str(ROOT / "eval" / "fit_eval_stacker_cached.py"),
        "--train-items", str(filtered_path),
        "--train-cache", str(args.train_cache),
        "--eval-items", str(args.eval_items),
        "--eval-cache", str(args.eval_cache),
        "--out", str(out_model),
        "--out-pred", str(out_pred),
        "--threshold", str(args.threshold),
    ]
    print("[run]", " ".join(cmd), file=sys.stderr)
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
