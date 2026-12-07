"""Year probe: can local layout/skeleton features predict exam year?

Zero paid calls. Reuses feature builders from eval/layout_probe.py; only the
label changes from CSAT/NONCSAT to year (binary pair).

Assumption (§5.5 source selection): years under the same curriculum/format
differ in content, not in the features this system reads.

  Same-regime pair (e.g. 2025 vs 2026)  → near chance (~0.5) if assumption holds
  Cross-regime pair (e.g. 2021 vs 2022) → above chance if the probe is not just weak

Both conditions together: the tool can separate years when regimes differ, but
not when they share a regime.

    python eval/year_probe.py --data data/pool.jsonl --years 2025,2026 --mode both
    python eval/year_probe.py --data data/pool.jsonl --years 2021,2022 --mode both
    python eval/year_probe.py --data data/pool.jsonl --years 2025,2026 --mode skeleton
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.layout_probe import (  # noqa: E402
    image_layout_feats,
    text_skeleton_feats,
    _resolve_image,
)

YEAR_RE = re.compile(r"(?:kice[_-]?)?(20[0-2][0-9])")


def _year_of(row: dict) -> str | None:
    blob = " ".join(
        str(row.get(k) or "")
        for k in ("source", "id", "doc_group", "group", "origin", "slot")
    )
    m = re.search(r"kice[_-]?(20[0-2][0-9])", blob)
    if m:
        return m.group(1)
    found = YEAR_RE.findall(blob)
    return found[0] if found else None


def load_year_pair(path: Path, years: tuple[str, str]) -> list[dict]:
    y0, y1 = years
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("gold") != "CSAT":
            continue
        y = _year_of(d)
        if y in (y0, y1):
            d = dict(d)
            d["_year"] = y
            out.append(d)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data" / "pool.jsonl"))
    ap.add_argument("--years", required=True, help="comma pair, e.g. 2025,2026")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=("image", "skeleton", "both"), default="both")
    ap.add_argument(
        "--balance",
        action="store_true",
        help="downsample majority year to minority count (per fold uses raw counts otherwise)",
    )
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    parts = [p.strip() for p in args.years.split(",") if p.strip()]
    if len(parts) != 2:
        raise SystemExit("--years needs exactly two values, e.g. 2025,2026")
    y0, y1 = parts[0], parts[1]

    rows = load_year_pair(Path(args.data), (y0, y1))
    X, y, used = [], [], []
    for r in rows:
        feats: list[float] = []
        if args.mode in ("image", "both"):
            img = _resolve_image(r)
            if img is None:
                if args.mode == "image":
                    continue
                feats.extend([0.0] * 12)
            else:
                try:
                    feats.extend(image_layout_feats(img))
                except Exception:
                    if args.mode == "image":
                        continue
                    feats.extend([0.0] * 12)
        if args.mode in ("skeleton", "both"):
            feats.extend(text_skeleton_feats(r.get("text") or ""))
        X.append(feats)
        y.append(0 if r["_year"] == y0 else 1)
        used.append(r)

    if not X:
        raise SystemExit(f"no rows for years={y0},{y1} mode={args.mode}")

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    n0 = int((y == 0).sum())
    n1 = int((y == 1).sum())
    print(
        f"year_probe {y0}vs{y1} rows={len(used)} {y0}={n0} {y1}={n1} "
        f"mode={args.mode} dim={X.shape[1]}",
        file=sys.stderr,
    )
    if n0 < 20 or n1 < 20:
        raise SystemExit(f"too few per year: {y0}={n0} {y1}={n1}")

    if args.balance:
        rng = np.random.default_rng(args.seed)
        i0 = np.where(y == 0)[0]
        i1 = np.where(y == 1)[0]
        m = min(len(i0), len(i1))
        pick = np.concatenate([
            rng.choice(i0, m, replace=False),
            rng.choice(i1, m, replace=False),
        ])
        rng.shuffle(pick)
        X, y = X[pick], y[pick]
        print(f"balanced to {m}+{m}", file=sys.stderr)

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    folds = min(args.folds, int(min(np.bincount(y))))
    if folds < 2:
        raise SystemExit("need ≥2 per class for stratified CV")
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=args.seed)
    accs = []
    for tr, te in skf.split(X, y):
        clf.fit(X[tr], y[tr])
        accs.append(float((clf.predict(X[te]) == y[te]).mean()))
    mean = float(np.mean(accs))
    chance = 0.5
    print("| pair | mode | n | folds | mean acc | vs chance | per-fold |")
    print("|---|---|---:|---:|---:|---|---|")
    print(
        f"| {y0} vs {y1} | {args.mode} | {len(y)} | {folds} | "
        f"{mean*100:.1f}% | {mean-chance:+.3f} | "
        f"{', '.join(f'{a*100:.1f}' for a in accs)} |"
    )
    if mean <= 0.58:
        print("→ near chance (layout/skeleton barely separates these years).",
              file=sys.stderr)
    elif mean >= 0.70:
        print("→ above chance (years leave a readable layout/skeleton signal).",
              file=sys.stderr)
    else:
        print("→ mild separation.", file=sys.stderr)


if __name__ == "__main__":
    main()
