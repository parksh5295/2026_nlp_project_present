"""Warn when frozen has combinations train barely covers.

    python eval/check_distribution_match.py
    python eval/check_distribution_match.py \\
      --train data/train_sample_300.jsonl \\
      --frozen data/frozen_only_txt_ocr.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path) -> list[dict]:
    return [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def _role(r: dict) -> str:
    return str(r.get("only_txt_role") or "unknown")


def _kind(r: dict) -> str:
    return str(r.get("standin_kind") or "core")


def _fmt(r: dict) -> str:
    # prefer cached extract field if present on row; else text heuristic
    for k in ("choice_format", "fmt"):
        if r.get(k):
            return str(r[k])
    text = r.get("text") or ""
    if any(ch in text for ch in "①②③④⑤"):
        return "circled"
    if any(f"{i}." in text[:200] or f"{i})" in text[:200] for i in range(1, 6)):
        return "numbered"
    return "없음_or_unknown"


def _ratio(c: Counter, key) -> float:
    n = sum(c.values()) or 1
    return c.get(key, 0) / n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "train_sample_300.jsonl")
    ap.add_argument(
        "--frozen", type=Path, default=ROOT / "data" / "frozen_only_txt_ocr.jsonl",
    )
    ap.add_argument("--min-train", type=int, default=3, help="warn if train count < this")
    args = ap.parse_args()

    train = _load(args.train)
    frozen = _load(args.frozen)
    print(f"train n={len(train)}  frozen n={len(frozen)}")

    axes = [
        ("only_txt_role", _role),
        ("standin_kind", _kind),
        ("gold×standin_kind", lambda r: (r.get("gold"), _kind(r))),
        ("gold×only_txt_role", lambda r: (r.get("gold"), _role(r))),
        ("choice_format_proxy", _fmt),
        ("gold×choice_format_proxy", lambda r: (r.get("gold"), _fmt(r))),
        (
            "gold×standin_kind×source_family",
            lambda r: (
                r.get("gold"),
                _kind(r),
                "geomjeong" if "geomjeong" in str(r.get("source") or "")
                else "cpa" if "cpa" in str(r.get("source") or "")
                else "kice" if "kice" in str(r.get("source") or "")
                else "other",
            ),
        ),
    ]

    warnings = 0
    for name, fn in axes:
        ct = Counter(fn(r) for r in train)
        cf = Counter(fn(r) for r in frozen)
        print(f"\n=== {name} ===")
        keys = sorted(set(ct) | set(cf), key=lambda k: (-cf.get(k, 0), str(k)))
        for k in keys:
            t, f = ct.get(k, 0), cf.get(k, 0)
            flag = ""
            if f > 0 and t < args.min_train:
                flag = "  ** WARN train≪frozen"
                warnings += 1
            elif f > 0 and _ratio(ct, k) + 1e-9 < 0.25 * _ratio(cf, k) and t < 10:
                flag = "  ** WARN ratio skew"
                warnings += 1
            print(f"  {k!r}: train={t} frozen={f}{flag}")

    print(f"\nwarnings={warnings}")
    if warnings:
        print(
            "Fix: add train rows for WARN combos before re-fit "
            "(do not hand-tune frozen-only rules).",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
