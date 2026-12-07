"""Extract-field year probe with positive/negative controls (zero paid calls).

Uses frozen_eval items + extracts_frozen_v14.jsonl (last-id wins).
Drops kNN features (year leakage via pool neighbors). Serve-parity surface text.

CV: StratifiedGroupKFold on doc_group + out-of-fold proba → ROC-AUC
(not fold-mean accuracy; year⊂doc_group nesting broke GroupKFold accuracy).
Null: label shuffle, same metric. Average AUC over --n-seeds.

Conditions:
  1) positive: CSAT(kice) vs CPA          — tool must work
  2) negative: kice_2026 vs mopyeong_2026 — floor when nothing to separate
  3) same regime: 2025 vs 2026
  4) cross regime: 2021 vs 2022

    python eval/year_probe_fields.py --modality all --n-perm 1000 --n-seeds 5
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.evidence import build_evidence  # noqa: E402
from csatgate.extract import parse_extract  # noqa: E402
from csatgate.input_surface import surface_text_for_item  # noqa: E402

DROP = {"knn_csat", "knn_non", "knn_margin", "knn_present"}


def _load_items(path: Path) -> dict[str, dict]:
    return {
        json.loads(l)["id"]: json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }


def _load_cache_last(path: Path) -> dict[str, dict]:
    seen: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "extract" in row and row.get("id"):
            seen[str(row["id"])] = row
    return seen


def year_tag(it: dict, crow: dict) -> str | None:
    src = str(it.get("source") or crow.get("source") or "")
    slot = str(it.get("frozen_slot") or crow.get("frozen_slot") or "")
    if "mopyeong" in src.lower() or slot == "csat_mopyeong":
        return "mopyeong_2026"
    m = re.search(r"kice[_-]?(20[0-2][0-9])", src)
    if m:
        return m.group(1)
    return None


def is_image(it: dict, crow: dict) -> bool:
    if (it.get("type") or crow.get("type") or "").lower() == "image":
        return True
    return bool(it.get("image_path") or crow.get("image_path"))


def doc_group(it: dict) -> str:
    return str(it.get("doc_group") or it.get("id") or "unknown")


def featurize(it: dict, crow: dict) -> dict[str, float]:
    ex = parse_extract(crow.get("extract") or {})
    text = surface_text_for_item(it, strip_image_pdf_text=True)
    bundle = build_evidence(text, ex, encoder_p=None, knn=None)
    feats = bundle.to_features()
    return {k: float(v) for k, v in feats.items() if k not in DROP}


def _balance(idxs: list[int], y: np.ndarray, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    i0 = [i for i in idxs if y[i] == 0]
    i1 = [i for i in idxs if y[i] == 1]
    m = min(len(i0), len(i1))
    if m < 8:
        return idxs
    pick = list(rng.choice(i0, m, replace=False)) + list(rng.choice(i1, m, replace=False))
    rng.shuffle(pick)
    return pick


def _oof_auc_bac(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    folds: int,
    seed: int,
) -> tuple[float, float]:
    """One OOF pass: ROC-AUC + balanced accuracy (not fold-mean accuracy)."""
    clf = make_pipeline(
        StandardScaler(with_mean=True),
        LogisticRegression(max_iter=4000, class_weight="balanced"),
    )
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    try:
        proba = cross_val_predict(
            clf, X, y, groups=groups, cv=cv, method="predict_proba",
        )[:, 1]
    except ValueError:
        return float("nan"), float("nan")
    if len(set(y.tolist())) < 2:
        return float("nan"), float("nan")
    auc = float(roc_auc_score(y, proba))
    bac = float(balanced_accuracy_score(y, (proba >= 0.5).astype(int)))
    return auc, bac


def run_condition(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    n_perm: int,
    seed: int,
    balance: bool,
    n_seeds: int = 5,
) -> dict:
    """StratifiedGroupKFold + OOF AUC; average over seeds; label-shuffle null on AUC."""
    idxs = list(range(len(y)))
    if balance:
        idxs = _balance(idxs, y, seed)
    Xb, yb, gb = X[idxs], y[idxs], groups[idxs]
    n0, n1 = int((yb == 0).sum()), int((yb == 1).sum())
    n_groups = len(set(gb.tolist()))
    folds = min(5, n0, n1, n_groups)
    if folds < 2:
        return {
            "n": len(yb), "n0": n0, "n1": n1, "groups": n_groups,
            "auc": float("nan"), "bac": float("nan"),
            "null_med": float("nan"), "null_lo": float("nan"), "null_hi": float("nan"),
            "p": float("nan"), "folds": folds, "error": "too_few",
        }

    aucs, bacs = [], []
    for s in range(seed, seed + n_seeds):
        auc, bac = _oof_auc_bac(Xb, yb, gb, folds=folds, seed=s)
        if not np.isnan(auc):
            aucs.append(auc)
            bacs.append(bac)
    if not aucs:
        return {
            "n": len(yb), "n0": n0, "n1": n1, "groups": n_groups, "folds": folds,
            "auc": float("nan"), "bac": float("nan"),
            "null_med": float("nan"), "null_lo": float("nan"), "null_hi": float("nan"),
            "p": float("nan"), "error": "cv_failed",
        }
    auc = float(np.mean(aucs))
    bac = float(np.mean(bacs))

    # Null: shuffle labels, keep groups; one seed per perm (fast); report AUC.
    rng = np.random.default_rng(seed)
    null = []
    for i in range(n_perm):
        yp = rng.permutation(yb)
        a, _ = _oof_auc_bac(Xb, yp, gb, folds=folds, seed=seed + i)
        if not np.isnan(a):
            null.append(a)
    null_a = np.asarray(null, dtype=float)
    if len(null_a) == 0 or np.isnan(auc):
        p = med = lo = hi = float("nan")
        in_null = False
    else:
        med = float(np.median(null_a))
        lo, hi = [float(x) for x in np.percentile(null_a, [2.5, 97.5])]
        p = float((null_a >= auc).mean())
        in_null = lo <= auc <= hi
    se = float(np.sqrt(0.25 / max(len(yb), 1)))
    return {
        "n": len(yb), "n0": n0, "n1": n1, "groups": n_groups, "folds": folds,
        "auc": auc, "bac": bac, "auc_seeds": aucs,
        "null_med": med, "null_lo": lo, "null_hi": hi, "p": p,
        "se_chance": se, "in_null": in_null, "n_seeds": n_seeds,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", type=Path, default=ROOT / "data" / "frozen_eval.jsonl")
    ap.add_argument(
        "--cache", type=Path,
        default=ROOT / ".factchat_cache" / "extracts_frozen_v14.jsonl",
    )
    ap.add_argument("--modality", choices=("all", "text", "image"), default="all")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-seeds", type=int, default=5,
                    help="average OOF AUC over this many StratifiedGroupKFold seeds")
    ap.add_argument("--no-balance", action="store_true")
    args = ap.parse_args()

    items = _load_items(args.items)
    cache = _load_cache_last(args.cache)
    rows = []
    for iid, crow in cache.items():
        it = items.get(iid)
        if it is None:
            continue
        if args.modality == "text" and is_image(it, crow):
            continue
        if args.modality == "image" and not is_image(it, crow):
            continue
        rows.append((it, crow))

    print(
        f"[load] rows={len(rows)} modality={args.modality} "
        f"n_perm={args.n_perm} n_seeds={args.n_seeds} "
        f"cv=StratifiedGroupKFold+OOF-AUC drop_knn={sorted(DROP)}",
        file=sys.stderr,
    )

    feat_dicts = [featurize(it, crow) for it, crow in rows]
    vec = DictVectorizer(sparse=False)
    X = vec.fit_transform(feat_dicts).astype(np.float64)
    groups = np.array([doc_group(it) for it, _ in rows])
    years = [year_tag(it, crow) for it, crow in rows]
    golds = [it.get("gold") for it, _ in rows]
    sources = [str(it.get("source") or "") for it, _ in rows]
    slots = [str(it.get("frozen_slot") or "") for it, _ in rows]

    def mask_and_labels(pred) -> tuple[np.ndarray, np.ndarray] | None:
        lab = []
        keep = []
        for i, row in enumerate(rows):
            v = pred(i)
            if v is None:
                continue
            keep.append(i)
            lab.append(v)
        if len(keep) < 16:
            return None
        return np.array(keep), np.array(lab, dtype=int)

    conditions = []

    # 1) positive: CSAT kice vs CPA
    def pos(i: int) -> int | None:
        g, src, slot = golds[i], sources[i], slots[i]
        if g == "CSAT" and (src.startswith("kice") or slot == "csat_kice"):
            return 1
        if g == "NONCSAT" and ("cpa" in src or slot == "cpa_exam"):
            return 0
        return None

    # 2) negative: 2026 kice vs mopyeong_2026
    def neg(i: int) -> int | None:
        if golds[i] != "CSAT":
            return None
        y = years[i]
        if y == "2026":
            return 0
        if y == "mopyeong_2026":
            return 1
        return None

    # 3) same regime 2025 vs 2026 (kice only)
    def same(i: int) -> int | None:
        if golds[i] != "CSAT":
            return None
        y = years[i]
        if y == "2025":
            return 0
        if y == "2026":
            return 1
        return None

    # 4) cross 2021 vs 2022
    def cross(i: int) -> int | None:
        if golds[i] != "CSAT":
            return None
        y = years[i]
        if y == "2021":
            return 0
        if y == "2022":
            return 1
        return None

    specs = [
        ("1_positive_csat_vs_cpa", pos, "must be high"),
        ("2_negative_2026_vs_mopyeong", neg, "should be chance"),
        ("3_same_2025_vs_2026", same, "chance if assumption holds"),
        ("4_cross_2021_vs_2022", cross, "above chance if regime visible"),
    ]

    print(
        "| condition | n (bal) | folds | AUC | BAC | null AUC med [95%] | "
        "p(null≥AUC) | in_null | note |"
    )
    print("|---|---:|---:|---:|---:|---|---:|---|---|")

    for name, fn, note in specs:
        ml = mask_and_labels(fn)
        if ml is None:
            print(f"| {name} | — | — | — | — | — | — | — | too few |")
            continue
        keep, y = ml
        stats = run_condition(
            X[keep], y, groups[keep],
            n_perm=args.n_perm, seed=args.seed,
            balance=not args.no_balance, n_seeds=args.n_seeds,
        )
        conditions.append((name, stats))
        if stats.get("error"):
            print(
                f"| {name} | {stats['n0']}+{stats['n1']} | {stats['folds']} | "
                f"— | — | — | — | — | {stats['error']} |"
            )
            continue
        print(
            f"| {name} | {stats['n0']}+{stats['n1']}={stats['n']} | {stats['folds']} | "
            f"{stats['auc']:.3f} | {stats['bac']:.3f} | "
            f"{stats['null_med']:.3f} "
            f"[{stats['null_lo']:.3f}–{stats['null_hi']:.3f}] | "
            f"{stats['p']:.3f} | "
            f"{'yes' if stats['in_null'] else 'NO'} | {note} |"
        )

    # pre-declared detection note
    if conditions:
        ns = [s["n"] for _, s in conditions if not s.get("error")]
        if ns:
            nmin = min(ns)
            se = np.sqrt(0.25 / nmin)
            print(
                f"\nDetection note: smallest balanced n={nmin}; "
                f"chance SE≈{se*100:.1f}%p; "
                f"effects ≲15%p are below reliable detection at this n "
                f"(declare before reading year pairs).",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
