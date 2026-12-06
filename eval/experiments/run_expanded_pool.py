"""확장 eval 풀 합치기 (~574 목표). 라벨은 새로 만들지 않고 로컬 JSONL만 병합.

기본 소스:
  data/frozen_eval.jsonl
  data/holdout_images_v6.jsonl / holdout_remainder.jsonl (있으면)
  --extra 추가 경로

출력: data/expanded_eval.jsonl, artifacts/expanded_eval_recipe.json

예:
    python eval/experiments/run_expanded_pool.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

DEFAULT_SOURCES = [
    DATA / "frozen_eval.jsonl",
    DATA / "holdout_images_v6.jsonl",
    DATA / "holdout_remainder.jsonl",
]


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", type=Path, action="append", default=[])
    ap.add_argument("--target", type=int, default=574)
    ap.add_argument("--out", type=Path, default=DATA / "expanded_eval.jsonl")
    ap.add_argument("--recipe", type=Path,
                    default=ROOT / "artifacts" / "expanded_eval_recipe.json")
    args = ap.parse_args()

    sources = list(DEFAULT_SOURCES) + list(args.extra)
    seen: set[str] = set()
    rows: list[dict] = []
    used: list[dict] = []
    for src in sources:
        chunk = _load(src)
        added = 0
        for r in chunk:
            iid = str(r.get("id") or "")
            if not iid or iid in seen:
                continue
            if str(r.get("gold") or "") not in {"CSAT", "NONCSAT"}:
                continue
            seen.add(iid)
            rows.append(r)
            added += 1
        used.append({"path": str(src), "exists": src.is_file(),
                     "rows_in_file": len(chunk), "added": added})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    recipe = {
        "target": args.target,
        "n_written": n,
        "gap_to_target": max(0, args.target - n),
        "out": str(args.out),
        "sources": used,
        "next_paid_steps": [
            "python eval/experiments/write_run_manifest.py --tag expanded574_extract --seed 0 --temperature 0",
            f"FACTCHAT_TEMPERATURE=0 python eval/cache_extracts.py "
            f"--devset {args.out} --out .factchat_cache/extracts_expanded.jsonl",
            "python eval/fit_eval_stacker_cached.py "
            "--train-items data/train_sample_fit_v9.jsonl "
            "--train-cache .factchat_cache/extracts_train_T3V6.jsonl "
            f"--eval-items {args.out} "
            "--eval-cache .factchat_cache/extracts_expanded.jsonl "
            "--out models/stacker_expanded.joblib --out-pred models/stacker_expanded.pred.csv",
            "python verify_report_numbers.py --pred models/stacker_expanded.pred.csv "
            f"--items {args.out}",
        ],
        "note": "n < 574이면 holdout 동기화하거나 --extra 로 행 추가 (train과 겹치지 않게).",
    }
    args.recipe.parent.mkdir(parents=True, exist_ok=True)
    args.recipe.write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"[expanded] wrote n={n} (target {args.target}) -> {args.out}")
    print(f"[expanded] recipe -> {args.recipe}")
    if n < args.target:
        print(f"[expanded] shortfall {args.target - n}: add --extra jsonl or sync holdout data")


if __name__ == "__main__":
    main()
