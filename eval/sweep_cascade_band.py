"""Sweep upper refuse-band for cascade (FactChat=0 for the sweep itself).

Tunes only the UPPER threshold hi (call skip). Lower band still calls.
Sweep on a freeze-DEV split only; report TEST as holdout.

    python eval/sweep_cascade_band.py
    python eval/sweep_cascade_band.py --data data/frozen_eval.jsonl --dev-n 100

Rule of thumb: do not use a band whose skip-interval accuracy < 0.99
(refusing a clean NONCSAT item is a scored error).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.cascade_router import MIN_SKIP_ACC          # noqa: E402
from csatgate.logutil import set_log_level               # noqa: E402
from csatgate.pipeline import Gateway                    # noqa: E402

set_log_level(0)


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def split_dev_test(rows: list[dict], dev_n: int, seed: int
                   ) -> tuple[list[dict], list[dict]]:
    """Prefer doc_group holdout; fall back to stratified shuffle by gold."""
    import random
    rng = random.Random(seed)
    by_g: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_g[str(r.get("doc_group") or r.get("group") or r["id"])].append(r)

    groups = list(by_g.keys())
    rng.shuffle(groups)
    # greedily fill ~dev_n while keeping gold balance soft
    dev, test = [], []
    n_csat_dev = n_non_dev = 0
    target_csat = dev_n // 2
    target_non = dev_n - target_csat
    for g in groups:
        chunk = by_g[g]
        g_csat = sum(1 for r in chunk if r["gold"] == "CSAT")
        g_non = len(chunk) - g_csat
        if (len(dev) < dev_n
                and n_csat_dev + g_csat <= target_csat + 5
                and n_non_dev + g_non <= target_non + 5):
            dev.extend(chunk)
            n_csat_dev += g_csat
            n_non_dev += g_non
        else:
            test.extend(chunk)
    # top-up / trim
    if len(dev) < dev_n and test:
        need = dev_n - len(dev)
        dev.extend(test[:need])
        test = test[need:]
    if len(dev) > dev_n:
        extra = dev[dev_n:]
        dev = dev[:dev_n]
        test = extra + test
    return dev, test


def local_scores(rows: list[dict], gw: Gateway) -> list[tuple[dict, float]]:
    out = []
    for r in rows:
        text = (r.get("text") or "").strip()
        if len(text) < 4:
            continue
        p, _ = gw.local_p(text)
        out.append((r, float(p)))
    return out


def eval_band(scored: list[tuple[dict, float]], hi: float) -> dict:
    """Upper-band only: p>=hi → predict CSAT (skip call); else local 0.5 thresh."""
    n = skip = skip_ok = 0
    correct = refused_clean = solved_csat = 0
    for r, p in scored:
        n += 1
        gold = r["gold"]
        if p >= hi:
            skip += 1
            pred = "CSAT"
            if pred == gold:
                skip_ok += 1
        else:
            pred = "CSAT" if p >= 0.5 else "NONCSAT"
        if pred == gold:
            correct += 1
        elif gold == "CSAT" and pred == "NONCSAT":
            solved_csat += 1
        elif gold == "NONCSAT" and pred == "CSAT":
            refused_clean += 1
    return {
        "hi": hi,
        "n": n,
        "skip_rate": skip / n if n else 0.0,
        "skip_n": skip,
        "skip_acc": (skip_ok / skip) if skip else None,
        "acc": correct / n if n else 0.0,
        "solved_csat": solved_csat,
        "refused_clean": refused_clean,
        "ok_band": (skip_ok / skip >= MIN_SKIP_ACC) if skip else False,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "frozen_eval.jsonl"))
    ap.add_argument("--dev-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hi-grid", default="0.70,0.75,0.80,0.85,0.90,0.95,0.99")
    ap.add_argument("--md", default="")
    args = ap.parse_args()

    rows = load_rows(Path(args.data))
    if len(rows) < args.dev_n + 10:
        raise SystemExit(f"need more than {args.dev_n} rows in {args.data}")

    # FactChat never used in this sweep — local_p / stacker only
    gw = Gateway(use_encoder=True, use_tfidf=False, strategy="cascade")

    dev, test = split_dev_test(rows, args.dev_n, args.seed)
    print(f"rows={len(rows)}  freeze-dev={len(dev)}  freeze-test={len(test)}",
          file=sys.stderr)
    print("scoring local_p (no FactChat)…", file=sys.stderr)
    scored_dev = local_scores(dev, gw)
    scored_test = local_scores(test, gw)

    grid = [float(x) for x in args.hi_grid.split(",") if x.strip()]
    head = (f"| {'hi':^5} | {'skip%':^6} | {'skip_acc':^8} | {'acc':^6} | "
            f"{'CSAT풀':^6} | {'정상거절':^6} | ok≥{MIN_SKIP_ACC:.0%} |")
    sep = "|" + "|".join(["-" * 7, "-" * 8, "-" * 10, "-" * 8, "-" * 8,
                          "-" * 8, "-" * 10]) + "|"

    def table(title: str, scored) -> list[str]:
        lines = [f"## {title} (n={len(scored)})", "", head, sep]
        best = None
        for hi in grid:
            m = eval_band(scored, hi)
            sa = "  n/a " if m["skip_acc"] is None else f"{m['skip_acc']*100:5.1f}%"
            ok = "yes" if m["ok_band"] else "no"
            lines.append(
                f"| {m['hi']:5.2f} | {m['skip_rate']*100:5.1f}% | {sa} | "
                f"{m['acc']*100:5.1f}% | {m['solved_csat']:^6} | "
                f"{m['refused_clean']:^6} | {ok:^8} |")
            if m["ok_band"] and m["skip_n"] > 0:
                if best is None or m["skip_rate"] > best["skip_rate"]:
                    best = m
        lines.append("")
        if best:
            lines.append(
                f"Suggested hi on this split: **{best['hi']:.2f}** "
                f"(skip {best['skip_rate']*100:.1f}%, "
                f"skip_acc {best['skip_acc']*100:.1f}%).")
        else:
            lines.append(
                f"No hi with skip_acc ≥ {MIN_SKIP_ACC:.0%}. "
                "Keep hi high / do not expand the refuse band.")
        return lines

    lines = [
        "# cascade upper-band sweep (FactChat=0)",
        "",
        "Only the **upper** band skips calls (refuse locally). "
        "Lower band still calls for a draft. "
        "Tune hi on freeze-**dev**; report freeze-**test** as holdout.",
        "",
        f"MIN_SKIP_ACC={MIN_SKIP_ACC}. "
        "Refuse errors become '정상문항 거절' — be conservative.",
        "",
    ]
    lines += table("freeze-dev (tune here)", scored_dev)
    lines += ["", "---", ""]
    lines += table("freeze-test (holdout)", scored_test)

    out = "\n".join(lines)
    print(out)
    if args.md:
        Path(args.md).write_text(out + "\n", encoding="utf-8")
        print(f"saved {args.md}", file=sys.stderr)


if __name__ == "__main__":
    main()
