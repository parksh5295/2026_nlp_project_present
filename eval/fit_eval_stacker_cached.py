"""Fit evidence stacker from FactChat extract caches; evaluate on frozen.

Zero paid calls. Uses cached extracts + local encoder/knn/rule features.

    # fit on train cache, eval on frozen cache (text-only companion ok)
    python eval/fit_eval_stacker_cached.py \\
      --train-items data/train_sample_300.jsonl \\
      --train-cache .factchat_cache/extracts_train_sample_300_v3.jsonl \\
      --eval-items data/frozen_only_txt.jsonl \\
      --eval-cache .factchat_cache/extracts_frozen_only_txt_v13.jsonl \\
      --out models/stacker.joblib \\
      --out-pred models/stacker.pred.csv

    # GroupKFold OOF on train only
    python eval/fit_eval_stacker_cached.py ... --group-cv 5

    # error × PUA / FN p-distribution (after pred dump exists)
    python eval/analyze_stacker_pred.py

Segments (eval report):
  CSAT 기출 (kice+mopyeong) / CSAT 창작 / NON 경계 (civil+cpa) /
  NON 쉬움 (kmmlu+casual+geomjeong) / core_text vs standin
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.evidence import ENCODER_FEATURES, build_evidence  # noqa: E402
from csatgate.extract import parse_extract  # noqa: E402
from csatgate.input_surface import surface_text_for_item  # noqa: E402
from csatgate.knn_index import get_default_index  # noqa: E402
from csatgate.stacker import Stacker, gate  # noqa: E402
from csatgate.textnorm import normalize_input  # noqa: E402
from csatgate.voters import EncoderVoter  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def _load_cache_last(path: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Last row wins. Returns (by_id, by_text_key)."""
    by_id: dict[str, dict] = {}
    by_key: dict[str, dict] = {}
    if not path.is_file():
        raise SystemExit(f"missing cache {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "extract" not in row:
            continue
        # (Old heuristic dropped vision rows with prompt_tokens<2500; FactChat
        # under-counts image tiles so that filter was a false negative.)
        iid = str(row.get("id") or "")
        tk = str(row.get("text_key") or "")
        if iid:
            by_id[iid] = row
        if tk:
            by_key[tk] = row
    return by_id, by_key


def _slot(row: dict) -> str:
    return str(
        row.get("frozen_slot")
        or row.get("train_slot")
        or row.get("slot")
        or ""
    )


def _segment(row: dict) -> str:
    slot = _slot(row)
    gold = row.get("gold")
    src = str(row.get("source") or "")
    if gold == "CSAT":
        if slot == "csat_synthetic" or "synthetic" in src:
            return "csat_synthetic"
        return "csat_official"  # kice + mopyeong
    if slot in ("civil_ko_en", "cpa_exam"):
        return "non_boundary"
    if src == "gongmuwon" or src.startswith("cpa"):
        return "non_boundary"
    return "non_easy"


def _join_extract(
    item: dict,
    by_id: dict[str, dict],
    by_key: dict[str, dict],
) -> dict | None:
    iid = str(item.get("id") or "")
    if iid and iid in by_id:
        return by_id[iid]
    from csatgate.extract import FactChatExtractor
    tk = FactChatExtractor.text_key(normalize_input(item.get("text") or ""))
    return by_key.get(tk)


def _build_rows(
    items: list[dict],
    by_id: dict[str, dict],
    by_key: dict[str, dict],
    *,
    enc: EncoderVoter,
    knn,
    strip_image_pdf_text: bool = True,
) -> tuple[list[Any], list[str], list[dict], list[str]]:
    bundles = []
    labels = []
    meta_rows = []
    missing = []
    enc_ok = getattr(enc, "model", None) is not None
    for it in items:
        crow = _join_extract(it, by_id, by_key)
        if crow is None:
            missing.append(str(it.get("id")))
            continue
        # Image items: ignore dataset PDF-clip text (serve = pixels + vision extract).
        text = surface_text_for_item(it, strip_image_pdf_text=strip_image_pdf_text)
        ex = parse_extract(crow.get("extract") or {})
        enc_p = None
        if enc_ok and text.strip():
            v = enc.vote(text)
            enc_p = None if v.abstained else float(v.p_csat)
        bundles.append(build_evidence(text, ex, encoder_p=enc_p, knn=knn))
        labels.append(str(it["gold"]))
        meta_rows.append({
            **it,
            "sent_as": crow.get("sent_as"),
            "cache_id": crow.get("id"),
            "surface_text_len": len(text),
        })
    return bundles, labels, meta_rows, missing


def _acc(preds: list[str], labels: list[str]) -> float:
    if not labels:
        return float("nan")
    return sum(p == g for p, g in zip(preds, labels)) / len(labels)


def _report_segments(
    meta_rows: list[dict],
    preds: list[str],
    labels: list[str],
) -> list[str]:
    lines = ["", "## segments", "", "| segment | n | acc |", "|---|---:|---:|"]
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(meta_rows):
        buckets[_segment(row)].append(i)
        role = row.get("only_txt_role") or "unknown"
        buckets[f"role:{role}"].append(i)
        buckets[f"slot:{_slot(row) or 'none'}"].append(i)

    order = [
        "csat_official", "csat_synthetic", "non_boundary", "non_easy",
        "role:core_text", "role:image_ocr_standin",
    ]
    seen = set()
    for name in order + sorted(k for k in buckets if k not in order):
        idxs = buckets.get(name) or []
        if not idxs:
            continue
        seen.add(name)
        a = _acc([preds[i] for i in idxs], [labels[i] for i in idxs])
        lines.append(f"| {name} | {len(idxs)} | {a:.3f} |")
    return lines


def _group_cv(
    bundles: list[Any],
    labels: list[str],
    groups: list[str],
    folds: int,
    seed: int,
) -> tuple[list[str], list[str]]:
    import numpy as np
    from sklearn.model_selection import GroupKFold

    y = np.array(labels)
    g = np.array(groups)
    n_groups = len(set(g))
    folds = min(folds, n_groups)
    if folds < 2:
        raise SystemExit(f"GroupKFold needs ≥2 groups, got {n_groups}")

    preds = ["NONCSAT"] * len(bundles)
    modes = ["unfit"] * len(bundles)
    X = np.zeros((len(bundles), 1))
    for tr, te in GroupKFold(folds).split(X, y, g):
        st = Stacker(model_path=Path("/nonexistent"))
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            st.fit(
                [bundles[i] for i in tr],
                [labels[i] for i in tr],
                out=Path(td) / "s.joblib",
            )
        for i in te:
            p, meta = st.predict_p(bundles[i])
            preds[i] = "CSAT" if p >= 0.5 else "NONCSAT"
            modes[i] = str(meta.get("mode") or meta.get("gate") or "?")
    return preds, modes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-items", type=Path, required=True)
    ap.add_argument("--train-cache", type=Path, required=True)
    ap.add_argument("--eval-items", type=Path, required=True)
    ap.add_argument("--eval-cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "stacker.joblib")
    ap.add_argument(
        "--out-pred", type=Path, default=ROOT / "models" / "stacker.pred.csv",
        help="per-id eval predictions CSV (id,gold,pred,p_csat,mode,slot,role)",
    )
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="CSAT decision threshold on p_csat")
    ap.add_argument("--group-cv", type=int, default=0,
                    help="GroupKFold folds on train (0=off); still fits full model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--keep-image-pdf-text",
        action="store_true",
        help="DEBUG: let type=image rows use dataset text (PDF clip). "
             "Default strips it so eval matches live image serve.",
    )
    args = ap.parse_args()

    train_items = _load_jsonl(args.train_items)
    eval_items = _load_jsonl(args.eval_items)
    tr_id, tr_key = _load_cache_last(args.train_cache)
    ev_id, ev_key = _load_cache_last(args.eval_cache)
    strip_img = not args.keep_image_pdf_text

    print(
        f"[cache] train unique id={len(tr_id)} key={len(tr_key)} | "
        f"eval unique id={len(ev_id)} key={len(ev_key)} | "
        f"strip_image_pdf_text={strip_img}",
        file=sys.stderr,
    )

    knn = get_default_index(rebuild=False)
    # Encoder features are off in the final design: skip loading weights entirely.
    enc = EncoderVoter() if ENCODER_FEATURES else None
    tr_b, tr_y, tr_meta, tr_miss = _build_rows(
        train_items, tr_id, tr_key, enc=enc, knn=knn,
        strip_image_pdf_text=strip_img,
    )
    ev_b, ev_y, ev_meta, ev_miss = _build_rows(
        eval_items, ev_id, ev_key, enc=enc, knn=knn,
        strip_image_pdf_text=strip_img,
    )
    if tr_miss:
        print(f"[warn] train missing extracts: {len(tr_miss)} e.g. {tr_miss[:5]}",
              file=sys.stderr)
    if ev_miss:
        print(f"[warn] eval missing extracts: {len(ev_miss)} e.g. {ev_miss[:5]}",
              file=sys.stderr)
    if len(tr_b) < 20:
        raise SystemExit(f"too few train bundles: {len(tr_b)}")
    if len(ev_b) < 20:
        raise SystemExit(f"too few eval bundles: {len(ev_b)}")

    print(
        f"[data] train={len(tr_b)} gold={dict(Counter(tr_y))} | "
        f"eval={len(ev_b)} gold={dict(Counter(ev_y))}",
        file=sys.stderr,
    )

    lines: list[str] = [
        "# stacker from FactChat extract cache",
        "",
        f"- train_items: `{args.train_items}`",
        f"- train_cache: `{args.train_cache}` (n_fit={len(tr_b)})",
        f"- eval_items: `{args.eval_items}`",
        f"- eval_cache: `{args.eval_cache}` (n_eval={len(ev_b)})",
        f"- class_weight: balanced (Stacker.fit)",
        "",
    ]

    if args.group_cv:
        groups = [
            str(r.get("doc_group") or r.get("id") or i)
            for i, r in enumerate(tr_meta)
        ]
        oof_preds, oof_modes = _group_cv(
            tr_b, tr_y, groups, args.group_cv, args.seed,
        )
        oof_acc = _acc(oof_preds, tr_y)
        print(f"[group-cv] folds={args.group_cv} train_OOF_acc={oof_acc:.3f}",
              file=sys.stderr)
        lines += [
            f"## GroupKFold OOF (train, folds={args.group_cv})",
            "",
            f"- acc: **{oof_acc:.3f}**",
            f"- mode counts: `{dict(Counter(oof_modes))}`",
            "",
        ]
        lines += _report_segments(tr_meta, oof_preds, tr_y)
        lines.append("")

    st = Stacker(model_path=Path("/nonexistent"))
    out = st.fit(tr_b, tr_y, out=args.out)
    print(f"[fit] saved → {out}  features={len(st.feature_names)}", file=sys.stderr)

    preds: list[str] = []
    modes: list[str] = []
    probs: list[float] = []
    thr = float(args.threshold)
    for b in ev_b:
        p, meta = st.predict_p(b)
        probs.append(float(p))
        preds.append("CSAT" if p >= thr else "NONCSAT")
        modes.append(str(meta.get("mode") or meta.get("gate") or "?"))

    # Per-id dump for error × PUA / threshold sweeps.
    pred_path = Path(args.out_pred)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    with pred_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "id", "gold", "pred", "p_csat", "mode", "slot", "role",
            "segment", "source", "correct",
        ])
        for row, gold, pred, p, mode in zip(
            ev_meta, ev_y, preds, probs, modes,
        ):
            w.writerow([
                row.get("id"),
                gold,
                pred,
                f"{p:.6f}",
                mode,
                _slot(row),
                row.get("only_txt_role") or "",
                _segment(row),
                row.get("source") or "",
                int(gold == pred),
            ])
    print(f"[wrote] {pred_path}  n={len(preds)}", file=sys.stderr)

    acc = _acc(preds, ev_y)
    lines += [
        "## frozen / eval held-out",
        "",
        f"- overall acc: **{acc:.3f}**  (n={len(ev_y)}, threshold={thr})",
        f"- mode counts: `{dict(Counter(modes))}`",
        f"- pred: `{dict(Counter(preds))}`",
        f"- predictions: `{pred_path}`",
        "",
    ]
    lines += _report_segments(ev_meta, preds, ev_y)

    # confusion quick
    tp = sum(p == "CSAT" and g == "CSAT" for p, g in zip(preds, ev_y))
    tn = sum(p == "NONCSAT" and g == "NONCSAT" for p, g in zip(preds, ev_y))
    fp = sum(p == "CSAT" and g == "NONCSAT" for p, g in zip(preds, ev_y))
    fn = sum(p == "NONCSAT" and g == "CSAT" for p, g in zip(preds, ev_y))
    lines += [
        "",
        "## confusion",
        "",
        f"- TP={tp} TN={tn} FP={fp} FN={fn}",
        "",
        "Next: `python eval/analyze_stacker_pred.py` "
        "(FN p-distribution / PUA×acc / gate vs lr).",
        "",
    ]

    report = "\n".join(lines)
    print(report)
    rep_path = args.out.with_suffix(".eval.md")
    rep_path.write_text(report, encoding="utf-8")
    print(f"[wrote] {rep_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
