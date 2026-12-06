"""Layout-only probe: can we classify CSAT vs NONCSAT with NO content?

Wipes semantic text. Uses image layout stats (and optional whitespace
skeleton of text). If accuracy >> 50%, the model is reading paper/layout
not the question — report that number.

    python eval/layout_probe.py --data data/pool.jsonl
    python eval/layout_probe.py --data data/frozen_eval.jsonl --folds 5
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LETTER = re.compile(r"[0-9A-Za-z가-힣ㄱ-ㅎㅏ-ㅣ]+")


def _resolve_image(row: dict) -> Path | None:
    from csatgate.paths import resolve_image
    return resolve_image(row, root=ROOT)


def image_layout_feats(path: Path) -> list[float]:
    im = Image.open(path).convert("L")
    # normalize size for comparable stats
    im = im.resize((512, 720))
    arr = np.asarray(im, dtype=np.float32) / 255.0
    h, w = arr.shape
    # brightness
    mean = float(arr.mean())
    std = float(arr.std())
    # whitespace ratio (near-white)
    white = float((arr > 0.92).mean())
    ink = float((arr < 0.55).mean())
    # edge-ish via simple gradient
    gy = np.abs(np.diff(arr, axis=0)).mean()
    gx = np.abs(np.diff(arr, axis=1)).mean()
    # horizontal projection entropy (row ink)
    row_ink = (arr < 0.7).mean(axis=1)
    row_ink = row_ink + 1e-8
    p = row_ink / row_ink.sum()
    ent = float(-(p * np.log(p)).sum())
    # margin emptiness (border bands)
    top = float(arr[: int(0.08 * h)].mean())
    bot = float(arr[-int(0.08 * h) :].mean())
    left = float(arr[:, : int(0.08 * w)].mean())
    right = float(arr[:, -int(0.08 * w) :].mean())
    aspect = float(h / max(w, 1))
    return [mean, std, white, ink, gy, gx, ent, top, bot, left, right, aspect]


def text_skeleton_feats(text: str) -> list[float]:
    """Destroy letters; keep only structure densities (no raw length).

    Length is excluded on purpose — short casual vs long exam items would
    otherwise make the probe trivially solve the task without 'layout'.
    """
    sk = LETTER.sub("X", text or "")
    n = max(len(sk), 1)
    lines = sk.splitlines() or [""]
    return [
        sk.count("\n") / n,
        sk.count(" ") / n,
        sk.count("X") / n,
        sum(ch in "①②③④⑤⑥⑦⑧⑨⑩" for ch in sk) / n,
        sum(ch in "?.![]," for ch in sk) / n,
        (sum(len(L) for L in lines) / max(len(lines), 1)) / 200.0,  # mean line len
    ]


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("gold") not in ("CSAT", "NONCSAT"):
            continue
        rows.append(d)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "pool.jsonl"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=("image", "skeleton", "both"), default="both")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    rows = load_rows(Path(args.data))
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
            # wipe content → skeleton only
            feats.extend(text_skeleton_feats(r.get("text") or ""))
        X.append(feats)
        y.append(1 if r["gold"] == "CSAT" else 0)
        used.append(r)

    if not X:
        raise SystemExit(f"no rows for mode={args.mode} (need images for --mode image)")
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[0] == 0:
        raise SystemExit(f"empty feature matrix for mode={args.mode}")
    print(
        f"probe rows={len(used)}  CSAT={int(y.sum())} NON={int((1-y).sum())}  "
        f"mode={args.mode}  dim={X.shape[1]}",
        file=sys.stderr,
    )
    if len(used) < 40 or len(set(y.tolist())) < 2:
        raise SystemExit("too few rows for probe")

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    accs = []
    for tr, te in skf.split(X, y):
        clf.fit(X[tr], y[tr])
        accs.append(float((clf.predict(X[te]) == y[te]).mean()))
    mean = float(np.mean(accs))
    print("| mode | folds | mean acc | per-fold |")
    print("|---|---|---|---|")
    print(
        f"| {args.mode} | {args.folds} | {mean*100:.1f}% | "
        f"{', '.join(f'{a*100:.1f}' for a in accs)} |"
    )
    print(file=sys.stderr)
    if mean >= 0.80:
        print(
            "⚠ layout probe ≥80% — 내용이 아니라 종이/조판 신호를 보는 중. "
            "피처·크롭·출처 누수를 먼저 줄이세요.",
            file=sys.stderr,
        )
    elif mean <= 0.60:
        print(
            "layout probe ~chance — 레이아웃만으로는 거의 못 가름 (상대적으로 안전).",
            file=sys.stderr,
        )
    else:
        print(
            "layout probe mid — 약한 조판 누수 가능. 문항 단위 크롭·그룹 분리 유지.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
