"""Zero-cost ($0) report tables from cached extracts + pred CSV.

Produces markdown tables ready to paste into the report:
  1. Table 11 (Exp 8): per-slot / modality / mode accuracy + 95% Wilson CI
  2. Sec 3.2  (Exp 4): standalone single-feature accuracy (All 300 vs Boundary 95)
  3. Table 12 (Exp 3): refit ablation (7 rows) + Overall / Text / Image split
  4. Table 10 (free):  rules-only (threshold 0.5 / LR) + local-only (= Exp 5)

Usage (on server where caches & pred CSV live) — canonical command, reproduces
models/report_tables_zero_cost.md (verified byte-identical 2026-12-03):
    python eval/report_tables_zero_cost.py \\
      --train-items data/train_sample_fit_v9.jsonl \\
      --train-cache .factchat_cache/extracts_train_T3V6.jsonl \\
      --eval-items  data/frozen_eval.jsonl \\
      --eval-cache  .factchat_cache/extracts_frozen_T3V6.jsonl \\
      --pred        models/stacker_T3.pred.csv
    (--out defaults to models/report_tables_zero_cost.md; do not point it at a
     canonical file unless you intend to overwrite it.)
"""
from __future__ import annotations

import argparse
import collections
import csv
import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.evidence import ENCODER_FEATURES, EvidenceBundle, build_evidence  # noqa: E402
from csatgate.extract import heuristic_extract, parse_extract  # noqa: E402
from csatgate.features import rule_score  # noqa: E402
from csatgate.input_surface import is_image_item, surface_text_for_item  # noqa: E402
from csatgate.knn_index import get_default_index  # noqa: E402
from csatgate.stacker import gate  # noqa: E402
from csatgate.voters import EncoderVoter  # noqa: E402
from eval.fit_eval_stacker_cached import (  # noqa: E402
    _build_rows,
    _join_extract,
    _load_cache_last,
    _load_jsonl,
    _slot,
)

BOUNDARY_SLOTS = ("civil_ko_en", "cpa_exam", "geomjeonggosi")


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ------------------------------------------------------------------ Table 11
def section_table11(pred_path: Path | None, eval_items: list[dict]) -> list[str]:
    lines = ["## 표 11 (실험 8) — slot / modality / mode별 정확도 + 95% Wilson CI", ""]
    if pred_path is None or not pred_path.is_file():
        lines.append(f"_(skipped: pred CSV not found: `{pred_path}`)_")
        return lines

    by_id = {str(r["id"]): r for r in eval_items}
    with pred_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    agg: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        it = by_id.get(str(r["id"]), {})
        mod = "image" if is_image_item(it) else "text"
        slot = r.get("slot") or _slot(it) or "unknown"
        mode = r.get("mode") or "unknown"
        ok = int(r["gold"] == r["pred"])
        fn = int((not ok) and r["gold"] == "CSAT")
        fp = int((not ok) and r["gold"] == "NONCSAT")
        for key in ("ALL", f"MODAL:{mod}", f"MODE:{mode}", f"slot:{slot}"):
            a = agg[key]
            a[0] += 1
            a[1] += ok
            a[2] += fn
            a[3] += fp

    lines.append("| 구분 | n | acc | 95% Wilson CI | FN | FP |")
    lines.append("|---|---:|---:|---|---:|---:|")
    order = (
        ["ALL", "MODAL:text", "MODAL:image", "MODE:gate", "MODE:lr"]
        + sorted(k for k in agg if k.startswith("slot:"))
    )
    for k in order:
        if k not in agg:
            continue
        n, c, fn, fp = agg[k]
        lo, hi = wilson_ci(c, n)
        lines.append(f"| {k} | {n} | {c/n:.3f} | [{lo:.3f}, {hi:.3f}] | {fn} | {fp} |")
    lines.append("")
    lines.append(
        "> 주의: n=10~35인 개별 slot은 95% CI가 ±15~25%p로 넓어 slot 간 유의차 주장이 아닌 분포 보고용이다."
    )
    return lines


# ------------------------------------------------------------------ Sec 3.2
def section_standalone_features(
    eval_items: list[dict],
    ev_by_id: dict[str, dict],
    ev_by_key: dict[str, dict],
) -> list[str]:
    lines = ["## 3.2절 (실험 4) — 피처 단독 판별력 (전체 300 vs 경계 95)", ""]
    joined: list[dict[str, Any]] = []
    for it in eval_items:
        crow = _join_extract(it, ev_by_id, ev_by_key)
        if crow is None:
            continue
        surface = surface_text_for_item(it, strip_image_pdf_text=True)
        ex = crow.get("extract") or {}
        b = build_evidence(surface, parse_extract(ex), encoder_p=None, knn=None)
        joined.append({
            "gold": str(it["gold"]),
            "slot": _slot(it),
            "surface": surface,
            "ex": ex,
            "feats": b.to_features(),
        })

    boundary = [r for r in joined if r["slot"] in BOUNDARY_SLOTS]
    csat_set = [r for r in joined if r["gold"] == "CSAT"]
    non_set = [r for r in joined if r["gold"] == "NONCSAT"]
    bnd_non = [r for r in boundary if r["gold"] == "NONCSAT"]
    # Boundary is all-NONCSAT by construction, so "accuracy" there is just
    # specificity. We report the false-fire rate (= 1 - specificity) instead.
    assert len(bnd_non) == len(boundary), "boundary set must be all NONCSAT"

    def _rate(fn: Callable[[dict], bool], subset: list[dict]) -> float:
        if not subset:
            return float("nan")
        return sum(1 for r in subset if bool(fn(r))) / len(subset)

    feat_fns: list[tuple[str, Callable[[dict], bool]]] = [
        ("①~⑤ 전부 (텍스트 표면)", lambda r: all(c in r["surface"] for c in "①②③④⑤")),
        ("①~⑤ 5지선다 (추출)", lambda r: r["ex"].get("choice_format") == "①~⑤"),
        ("[N점] 배점 있음 (추출)", lambda r: (r["ex"].get("point_label") or "없음") != "없음"),
        ("①~④ 4지선다 (추출)", lambda r: r["ex"].get("choice_format") == "①~④"),
        ("교육과정 OOV ≥ 2 (추출/규칙)", lambda r: r["feats"].get("n_oov", 0.0) >= 2.0),
        ("수능형 발문 ≥ 1 (규칙)", lambda r: r["feats"].get("rule_n_csat_stems", 0.0) >= 1.0),
        ("문항번호 1~45 (규칙/추출)", lambda r: r["feats"].get("qn_in_csat_range", 0.0) >= 1.0),
        ("고교/중학 범위 (추출)", lambda r: r["ex"].get("max_education_level") in ("고교", "중학")),
    ]

    lines.append(
        f"| 단일 피처 (발화 = 참) | CSAT 발화율 (재현, n={len(csat_set)}) | "
        f"NONCSAT 발화율 (n={len(non_set)}) | "
        f"경계 NONCSAT 오발률 (n={len(boundary)}) | P(CSAT \\| 발화) |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for name, fn in feat_fns:
        rc = _rate(fn, csat_set)
        rn = _rate(fn, non_set)
        rb = _rate(fn, bnd_non)
        n_fire_c = rc * len(csat_set)
        n_fire_n = rn * len(non_set)
        prec = n_fire_c / (n_fire_c + n_fire_n) if (n_fire_c + n_fire_n) > 0 else float("nan")
        lines.append(f"| {name} | {rc:.2f} | {rn:.2f} | {rb:.2f} | {prec:.2f} |")
    lines.append("")
    lines.append(
        "> 경계 95 = `civil_ko_en` + `cpa_exam` + `geomjeonggosi`, 전부 NONCSAT. "
        "따라서 경계에서의 정확도 = 특이도이며, 여기서는 '경계 NONCSAT 오발률'(CSAT 방향 피처가 잘못 켜지는 비율)로 본다. "
        "이미지 문항은 실전과 동일하게 PDF-clip 표면 텍스트를 비움."
    )
    return lines


# ------------------------------------------------------------------ Ablation
def _fit_lr(
    tr_bundles: list[EvidenceBundle],
    tr_labels: list[str],
    feature_names: list[str],
):
    X = np.array(
        [[b.to_features().get(n, 0.0) for n in feature_names] for b in tr_bundles]
    )
    y = np.array([1 if l == "CSAT" else 0 for l in tr_labels])
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
    )
    clf.fit(X, y)
    return clf


def _eval_lr(
    clf,
    feature_names: list[str],
    ev_bundles: list[EvidenceBundle],
    ev_labels: list[str],
    ev_meta: list[dict],
    *,
    use_gate: bool = True,
    threshold: float = 0.5,
) -> dict[str, Any]:
    preds: list[str] = []
    for b in ev_bundles:
        p = None
        if use_gate:
            forced, _ = gate(b)
            if forced is not None:
                p = forced
        if p is None:
            f = b.to_features()
            x = np.array([[f.get(n, 0.0) for n in feature_names]])
            p = float(clf.predict_proba(x)[0][1])
        preds.append("CSAT" if p >= threshold else "NONCSAT")

    def _sub_acc(mask: list[bool]) -> float:
        sub = [(p, g) for p, g, m in zip(preds, ev_labels, mask) if m]
        return sum(p == g for p, g in sub) / len(sub) if sub else float("nan")

    is_img = [is_image_item(m) for m in ev_meta]
    is_txt = [not x for x in is_img]
    fn = sum(1 for p, g in zip(preds, ev_labels) if g == "CSAT" and p == "NONCSAT")
    fp = sum(1 for p, g in zip(preds, ev_labels) if g == "NONCSAT" and p == "CSAT")
    return {
        "all": _sub_acc([True] * len(preds)),
        "text": _sub_acc(is_txt),
        "image": _sub_acc(is_img),
        "fn": fn,
        "fp": fp,
        "preds": preds,  # 문항별 예측 (McNemar 덤프용; 표 출력에는 쓰이지 않음)
    }


def _match_drop(name: str, patterns: tuple[str, ...]) -> bool:
    for p in patterns:
        if p.endswith("*"):
            if name.startswith(p[:-1]):
                return True
        elif name == p:
            return True
    return False


def _dump_preds(path: Path, items: list[dict], preds: list[str]) -> None:
    """Write per-item predictions for paired (McNemar) comparison. Writes only this file."""
    if len(items) != len(preds):
        raise ValueError(f"dump length mismatch: items={len(items)} preds={len(preds)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "gold", "pred", "correct"])
        for it, p in zip(items, preds):
            gold = str(it["gold"])
            w.writerow([str(it["id"]), gold, p, int(gold == p)])


def _pred_result(pred_path: Path | None, eval_items: list[dict]) -> dict[str, Any] | None:
    """Accuracy/FN/FP computed straight from the served-model pred CSV (canonical)."""
    if pred_path is None or not pred_path.is_file():
        return None
    by_id = {str(r["id"]): r for r in eval_items}
    with pred_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    oks, mods, fn, fp = [], [], 0, 0
    for r in rows:
        it = by_id.get(str(r["id"]), {})
        ok = r["gold"] == r["pred"]
        oks.append(ok)
        mods.append("image" if is_image_item(it) else "text")
        fn += int((not ok) and r["gold"] == "CSAT")
        fp += int((not ok) and r["gold"] == "NONCSAT")

    def _acc(sel: str | None) -> float:
        xs = [o for o, m in zip(oks, mods) if sel is None or m == sel]
        return sum(xs) / len(xs) if xs else float("nan")

    return {"all": _acc(None), "text": _acc("text"), "image": _acc("image"),
            "fn": fn, "fp": fp, "n": len(rows)}


def section_ablation_and_free_table10(
    train_items: list[dict],
    tr_by_id: dict[str, dict],
    tr_by_key: dict[str, dict],
    eval_items: list[dict],
    ev_by_id: dict[str, dict],
    ev_by_key: dict[str, dict],
    pred_path: Path | None = None,
) -> list[str]:
    # Encoder features are off in the final design; do not load weights.
    enc = EncoderVoter() if ENCODER_FEATURES else None
    knn = get_default_index()

    tr_b, tr_y, _, _ = _build_rows(
        train_items, tr_by_id, tr_by_key, enc=enc, knn=knn, strip_image_pdf_text=True
    )
    ev_b, ev_y, ev_meta, _ = _build_rows(
        eval_items, ev_by_id, ev_by_key, enc=enc, knn=knn, strip_image_pdf_text=True
    )

    all_feats = sorted({k for b in tr_b for k in b.to_features().keys()})

    # Full model
    full_clf = _fit_lr(tr_b, tr_y, all_feats)
    full_res = _eval_lr(full_clf, all_feats, ev_b, ev_y, ev_meta, use_gate=True)
    # McNemar용 덤프: 스크립트 내부 재적합 Full (같은 파이프라인 비교 대상). 새 파일만 쓰고 표는 그대로.
    _dump_preds(ROOT / "models" / "stacker_full_refit.pred.csv", ev_meta, full_res["preds"])
    nogate_res = _eval_lr(full_clf, all_feats, ev_b, ev_y, ev_meta, use_gate=False)

    drop_groups: list[tuple[str, tuple[str, ...]]] = [
        ("- 배점", ("has_point_label", "rule_has_points")),
        ("- 문항번호", ("qn", "qn_in_csat_range", "qn_short_answer_range", "no_choice_and_short_answer")),
        ("- OOV/교육과정", ("n_oov", "n_concepts_outside_hs", "in_scope_hits", "level_*")),
        ("- kNN", ("knn_*",)),
    ]
    # (encoder row intentionally absent: encoder features are not in the final feature set)

    # Local-only (= Exp 5 = - LLM extract all): replace extract with heuristic_extract(surface)
    def _build_local_only(items: list[dict]):
        bs, ys, ms = [], [], []
        enc_ok = getattr(enc, "model", None) is not None
        for it in items:
            surface = surface_text_for_item(it, strip_image_pdf_text=True)
            ex = heuristic_extract(surface)
            enc_p = None
            if enc_ok and surface.strip():
                v = enc.vote(surface)
                enc_p = None if v.abstained else float(v.p_csat)
            bs.append(build_evidence(surface, ex, encoder_p=enc_p, knn=knn))
            ys.append(str(it["gold"]))
            ms.append(it)
        return bs, ys, ms

    tr_loc_b, tr_loc_y, _ = _build_local_only(train_items)
    ev_loc_b, ev_loc_y, ev_loc_m = _build_local_only(eval_items)
    loc_feats = sorted({k for b in tr_loc_b for k in b.to_features().keys()})
    loc_clf = _fit_lr(tr_loc_b, tr_loc_y, loc_feats)
    loc_res = _eval_lr(loc_clf, loc_feats, ev_loc_b, ev_loc_y, ev_loc_m, use_gate=True)
    # McNemar용 덤프: 로컬 전용 (= no_extract). 새 파일만 쓰고 표는 그대로.
    _dump_preds(ROOT / "models" / "stacker_no_extract.pred.csv", ev_loc_m, loc_res["preds"])

    lines = ["## 표 12 (실험 3) — 재적합 기반 Ablation (전체 / 텍스트 / 이미지)", ""]
    lines.append("| 변형 | 전체 acc | Δ(전체) | 텍스트 acc | 이미지 acc | FN | FP |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    pred_res = _pred_result(pred_path, eval_items)
    base_all = pred_res["all"] if pred_res is not None else full_res["all"]

    def _row(label: str, r: dict[str, Any]) -> str:
        delta = r["all"] - base_all
        return (
            f"| {label} | {r['all']:.3f} | {delta:+.3f} | {r['text']:.3f} | "
            f"{r['image']:.3f} | {r['fn']} | {r['fp']} |"
        )

    if pred_res is not None:
        lines.append(_row("Full — 정본 pred CSV (서빙과 동일)", pred_res))
    lines.append(_row("Full — 스크립트 내부 재적합 (비교용)", full_res))
    lines.append(_row("- 게이트 (LR만, 재적합 없음)", nogate_res))
    for label, pats in drop_groups:
        kept = [f for f in all_feats if not _match_drop(f, pats)]
        clf = _fit_lr(tr_b, tr_y, kept)
        res = _eval_lr(clf, kept, ev_b, ev_y, ev_meta, use_gate=True)
        lines.append(_row(label, res))
    lines.append(_row("- LLM 추출 전체 (= 실험 5, 호출 0)", loc_res))
    lines.append("")
    lines.append(
        "> 300문항에서 1건 = 0.33%p, 95% CI ≈ ±2%p이므로 |Δ| < 0.015(5건 미만)는 단독 기여 확인 불가로 해석한다."
    )

    # Table 10 free rows
    # 1) Rules-only threshold 0.5 (no training, surface text only)
    rule_preds = []
    for it in eval_items:
        surface = surface_text_for_item(it, strip_image_pdf_text=True)
        p, _ = rule_score(surface) if surface.strip() else (0.5, {})
        rule_preds.append("CSAT" if p >= 0.5 else "NONCSAT")
    is_img = [is_image_item(m) for m in eval_items]
    is_txt = [not x for x in is_img]
    ev_gold_all = [str(it["gold"]) for it in eval_items]
    rule_thr = {
        "all": sum(p == g for p, g in zip(rule_preds, ev_gold_all)) / len(ev_gold_all),
        "text": sum(p == g for p, g, m in zip(rule_preds, ev_gold_all, is_txt) if m) / sum(is_txt),
        "image": sum(p == g for p, g, m in zip(rule_preds, ev_gold_all, is_img) if m) / sum(is_img),
        "fn": sum(1 for p, g in zip(rule_preds, ev_gold_all) if g == "CSAT" and p == "NONCSAT"),
        "fp": sum(1 for p, g in zip(rule_preds, ev_gold_all) if g == "NONCSAT" and p == "CSAT"),
    }

    # 2) Rules-only LR (local rule_* features on heuristic_extract surface)
    rule_feats = [f for f in loc_feats if f.startswith("rule_")]
    rule_lr_clf = _fit_lr(tr_loc_b, tr_loc_y, rule_feats)
    rule_lr_res = _eval_lr(rule_lr_clf, rule_feats, ev_loc_b, ev_loc_y, ev_loc_m, use_gate=False)

    lines += [
        "",
        "## 표 10 시스템 비교 (호출 열 = 서빙 시 질문당 호출 상한)",
        "",
        "| 시스템 | 서빙 호출 상한 | 전체 acc | 텍스트 acc | 이미지 acc | FN | FP |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| 규칙만 (미학습 임계 0.5, 폴백 C) | 0 | {rule_thr['all']:.3f} | {rule_thr['text']:.3f} | {rule_thr['image']:.3f} | {rule_thr['fn']} | {rule_thr['fp']} |",
        f"| 규칙 피처 LR (로컬 rule_*) | 0 | {rule_lr_res['all']:.3f} | {rule_lr_res['text']:.3f} | {rule_lr_res['image']:.3f} | {rule_lr_res['fn']} | {rule_lr_res['fp']} |",
        f"| 로컬 stacker만 (= 실험 5) | 0 | {loc_res['all']:.3f} | {loc_res['text']:.3f} | {loc_res['image']:.3f} | {loc_res['fn']} | {loc_res['fp']} |",
    ]
    if pred_res is not None:
        lines.append(
            f"| 제안 시스템 (evidence, 정본 pred CSV) | 1 (평가는 캐시 재사용, 실호출 0) | {pred_res['all']:.3f} | {pred_res['text']:.3f} | {pred_res['image']:.3f} | {pred_res['fn']} | {pred_res['fp']} |"
        )
    else:
        lines.append(
            f"| 제안 시스템 (evidence, 스크립트 내부 재적합 — pred CSV 없음) | 1 | {full_res['all']:.3f} | {full_res['text']:.3f} | {full_res['image']:.3f} | {full_res['fn']} | {full_res['fp']} |"
        )
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-items", type=Path, required=True)
    ap.add_argument("--train-cache", type=Path, required=True)
    ap.add_argument("--eval-items", type=Path, required=True)
    ap.add_argument("--eval-cache", type=Path, required=True)
    ap.add_argument("--pred", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "report_tables_zero_cost.md")
    args = ap.parse_args()

    train_items = _load_jsonl(args.train_items)
    eval_items = _load_jsonl(args.eval_items)
    tr_by_id, tr_by_key = _load_cache_last(args.train_cache)
    ev_by_id, ev_by_key = _load_cache_last(args.eval_cache)

    out_lines: list[str] = ["# Zero-cost Report Tables (frozen_eval n=300)", ""]
    out_lines += section_table11(args.pred, eval_items)
    out_lines += ["", ""]
    out_lines += section_standalone_features(eval_items, ev_by_id, ev_by_key)
    out_lines += ["", ""]
    out_lines += section_ablation_and_free_table10(
        train_items, tr_by_id, tr_by_key, eval_items, ev_by_id, ev_by_key,
        pred_path=args.pred,
    )

    text = "\n".join(out_lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    print(f"[wrote] {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
