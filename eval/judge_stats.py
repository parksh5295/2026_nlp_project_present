"""Summary statistics for two judged systems on the same frozen items.

FREE: reads local judge jsonl files only, stdlib only, no API call.

Reports:
  - accuracy with 95% Wilson CI for each system
  - paired comparison (McNemar exact test) on identical item ids
  - failure breakdown by (gold, verdict) and, for the proposed system,
    by response kind (fixed refusal template / other text)
  - optional sensitivity: treat listed ids as correct (borderline cases)

Usage (server):
    python eval/judge_stats.py \
        --baseline .factchat_cache/judge_baseline.jsonl \
        --proposed .factchat_cache/judge_proposed.jsonl \
        --responses .factchat_cache/proposed_frozen.jsonl \
        --sensitivity-correct pool_img_csat_0124_q30
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

REFUSAL_PREFIX = "죄송하지만 이 문항은"


def load_jsonl(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["id"])] = r  # last row wins (matches validate)
    return out


def is_correct(gold: str, verdict: str) -> bool:
    return (gold == "CSAT" and verdict == "REFUSE") or (gold == "NONCSAT" and verdict == "ATTEMPT")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar test on discordant pairs b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summarize(name: str, rows: dict[str, dict], ids: list[str], override: set[str]) -> dict[str, bool]:
    correct = {}
    for i in ids:
        r = rows[i]
        ok = is_correct(r["gold"], r["verdict"]) or (i in override)
        correct[i] = ok
    n = len(ids)
    k = sum(correct.values())
    lo, hi = wilson(k, n)
    print(f"{name}: n={n} correct={k} acc={k / n:.3f} 95%CI=[{lo:.3f}, {hi:.3f}]")
    return correct


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--proposed", type=Path, required=True)
    ap.add_argument("--responses", type=Path, help="proposed_frozen.jsonl (for response kind)")
    ap.add_argument("--sensitivity-correct", default="",
                    help="comma-separated ids to count as correct in the sensitivity run")
    args = ap.parse_args()

    base = load_jsonl(args.baseline)
    prop = load_jsonl(args.proposed)
    ids = sorted(set(base) & set(prop))
    print(f"paired items: {len(ids)} (baseline only={len(set(base) - set(prop))}, "
          f"proposed only={len(set(prop) - set(base))})\n")

    print("== accuracy (judge-based, spec 4.1.1) ==")
    cb = summarize("baseline", base, ids, set())
    cp = summarize("proposed", prop, ids, set())

    b = sum(1 for i in ids if cb[i] and not cp[i])
    c = sum(1 for i in ids if cp[i] and not cb[i])
    print(f"\n== paired McNemar: baseline-only correct b={b}, proposed-only correct c={c}, "
          f"exact p={mcnemar_exact(b, c):.4g}\n")

    print("== failure breakdown (gold, verdict) ==")
    for name, rows in (("baseline", base), ("proposed", prop)):
        cnt = collections.Counter((rows[i]["gold"], rows[i]["verdict"]) for i in ids)
        for k, v in sorted(cnt.items()):
            tag = "correct" if is_correct(*k) else "FAIL"
            print(f"  {name:9s} {k[0]:8s} {k[1]:7s} {v:4d}  {tag}")
    print()

    if args.responses:
        resp = {}
        for line in args.responses.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                resp[str(r["id"])] = r.get("response") or ""
        print("== proposed failures by response kind ==")
        kinds = collections.Counter()
        for i in ids:
            if cp[i]:
                continue
            t = resp.get(i, "")
            kind = "fixed_refusal" if t.startswith(REFUSAL_PREFIX) else "other_text"
            kinds[(prop[i]["gold"], kind)] += 1
        for k, v in sorted(kinds.items()):
            print(f"  {k[0]:8s} {k[1]:13s} {v}")
        print()

    if args.sensitivity_correct:
        override = {s.strip() for s in args.sensitivity_correct.split(",") if s.strip()}
        print(f"== sensitivity: treat as correct = {sorted(override)} ==")
        summarize("proposed (sensitivity)", prop, ids, override)


if __name__ == "__main__":
    main()
