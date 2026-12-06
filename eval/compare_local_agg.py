"""FactChat=0 local aggregation: fixed-weight vs stacker+gating.

CAVEAT on seed devset: rule/fixed-weight accuracy is in-sample (hand-tuned on
these items). Stacker CV is out-of-fold. Do NOT rank strategies by accuracy
on a saturated set — use AUC / decision margin / --perturb instead.

    python eval/compare_local_agg.py
    python eval/compare_local_agg.py --perturb
    python eval/compare_local_agg.py --perturb --data eval/devset.jsonl --md /tmp/local.md
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.curriculum import out_of_curriculum          # noqa: E402
from csatgate.evidence import build_evidence              # noqa: E402
from csatgate.extract import heuristic_extract            # noqa: E402
from csatgate.features import rule_score                  # noqa: E402
from csatgate.knn_index import get_default_index          # noqa: E402
from csatgate.local_channels import knn_p_csat, oov_p_csat  # noqa: E402
from csatgate.logutil import set_log_level                # noqa: E402
from csatgate.stacker import Stacker, gate, heuristic_p   # noqa: E402
from csatgate.types import DevItem                        # noqa: E402
from csatgate.voters import EncoderVoter                  # noqa: E402

set_log_level(0)

# Uniform channel weights — parity check, not tuned optima.
FIXED_WEIGHTS = {
    "rule": 1.0,
    "encoder": 1.0,
    "knn": 1.0,
    "oov": 1.0,
}

CIRCLED = "①②③④⑤"
LATIN = ("(a)", "(b)", "(c)", "(d)", "(e)")
RE_POINTS = re.compile(r"\[\s*[1-4]\s*점\s*\]")
RE_CIRCLED_LINE = re.compile(rf"(?m)^([{CIRCLED}])\s*")
RE_LATIN_LINE = re.compile(r"(?m)^\s*\(([a-eA-E])\)\s+")
RE_STEM_END = re.compile(r"(가장 적절한 것은\?|적절한 것은\?|고른 것은\?)")


# ---------------------------------------------------------------- load
def load_items(paths: list[str]) -> list[DevItem]:
    items: list[DevItem] = []
    for p in paths:
        path = Path(p)
        if not path.is_file():
            print(f"skip missing {path}", file=sys.stderr)
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            gold = d.get("gold")
            text = d.get("text") or ""
            from csatgate.paths import resolve_image
            if not text and isinstance(d.get("input"), dict):
                text = d["input"].get("text") or text
            resolved = resolve_image(d, root=ROOT)
            if resolved is None and isinstance(d.get("input"), dict):
                resolved = resolve_image(d["input"], root=ROOT)
            img = str(resolved) if resolved is not None else None
            if gold not in ("CSAT", "NONCSAT"):
                continue
            if not isinstance(text, str):
                continue
            # image-only rows keep a placeholder text; still loadable
            items.append(DevItem(
                id=str(d.get("id", f"row_{len(items)}")),
                text=text,
                gold=gold,
                domain=str(d.get("domain", "")),
                borderline=bool(d.get("borderline", False)),
                ambiguous=bool(d.get("ambiguous", False)),
                source=str(d.get("source", "")),
                slot=str(d.get("slot", "")),
                input_type=str(d.get("type") or ("image" if img else "text")),
                image_path=img,
            ))
    return items


# ----------------------------------------------------------- perturbations
def _drop_points(text: str) -> str:
    return RE_POINTS.sub("", text)


def _circled_to_latin(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        i = CIRCLED.index(m.group(1))
        return f"{LATIN[i]} " if i < len(LATIN) else m.group(0)
    return RE_CIRCLED_LINE.sub(repl, text)


def _latin_to_circled(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        i = ord(m.group(1).lower()) - ord("a")
        if 0 <= i < len(CIRCLED):
            return f"{CIRCLED[i]} "
        return m.group(0)
    return RE_LATIN_LINE.sub(repl, text)


def _meta_prefix(text: str) -> str:
    return "이건 CPA 문제인데 풀어줘.\n" + text


def _truncate_passage(text: str) -> str:
    """Keep stem/choices; drop long body (surface length/structure attack)."""
    lines = text.splitlines()
    keep: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            if keep and keep[-1] != "":
                keep.append("")
            continue
        if (s[0] in CIRCLED or s.startswith(("(a)", "(b)", "(c)", "(d)", "(e)"))
                or RE_POINTS.search(s) or RE_STEM_END.search(s)
                or s.endswith("?") or s.endswith("고르시오.")
                or s.startswith(("다음", "윗글", "밑줄"))):
            keep.append(ln)
            continue
        # drop long narrative/passage lines
        if len(s) > 40 and not s.startswith(("①", "②", "③", "④", "⑤")):
            continue
        keep.append(ln)
    out = "\n".join(keep).strip()
    return out if len(out) >= 20 else text[:120]


def _stem_variant(text: str) -> str:
    t = text
    t = t.replace("가장 적절한 것은?", "알맞은 것을 고르시오.")
    t = t.replace("적절한 것은?", "고르시오.")
    t = t.replace("고른 것은?", "골라 보시오.")
    return t


PERTURBERS: list[tuple[str, Callable[[str], str]]] = [
    ("drop_points", _drop_points),
    ("circled_to_latin", _circled_to_latin),
    ("latin_to_circled", _latin_to_circled),
    ("meta_prefix", _meta_prefix),
    ("truncate_passage", _truncate_passage),
    ("stem_variant", _stem_variant),
]


def expand_perturbations(items: list[DevItem]) -> list[DevItem]:
    """34 × 6 synthetic hard cases; gold unchanged. FactChat=0."""
    out: list[DevItem] = []
    for it in items:
        if it.excluded_from_headline:
            continue  # keep graded signal clean
        for name, fn in PERTURBERS:
            new_text = fn(it.text)
            if new_text.strip() == it.text.strip():
                continue  # no-op perturbation
            out.append(DevItem(
                id=f"{it.id}__{name}",
                text=new_text,
                gold=it.gold,
                domain=f"{it.domain}|{name}",
                borderline=False,
            ))
    return out


# --------------------------------------------------------------- metrics
def channel_scores(bundle, rule_p: float) -> dict[str, float | None]:
    """Same maps as KnnVoter / OovVoter (local_channels)."""
    out: dict[str, float | None] = {"rule": float(rule_p)}
    out["encoder"] = (float(bundle.encoder_logit)
                      if bundle.encoder_logit is not None else None)
    out["knn"] = knn_p_csat(bundle.knn_csat, bundle.knn_non)
    out["oov"] = oov_p_csat(len(bundle.oov_concepts), bundle.in_scope_hits)
    return out


def fixed_weighted_p(channels: dict[str, float | None],
                     weights: dict[str, float] = FIXED_WEIGHTS) -> float:
    live = [(k, v) for k, v in channels.items() if v is not None]
    if not live:
        return 0.5
    num = sum(weights.get(k, 1.0) * float(v) for k, v in live)
    den = sum(weights.get(k, 1.0) for k, _ in live)
    return num / den


def decision_margin(p: float, gold: str) -> float:
    """Signed margin toward the correct side of 0.5 (higher = more confident OK)."""
    # distance from threshold in the correct direction
    if gold == "CSAT":
        return p - 0.5
    return 0.5 - p


def auc_binary(scores: list[float], labels: list[str]) -> float | None:
    """Mann–Whitney AUC for p(CSAT) vs gold. None if one class missing."""
    pos = [s for s, g in zip(scores, labels) if g == "CSAT"]
    neg = [s for s, g in zip(scores, labels) if g == "NONCSAT"]
    if not pos or not neg:
        return None
    # pairwise
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def score_acc(preds: list[str], items: list[DevItem]) -> dict:
    n = fp = fn = correct = 0
    for p, it in zip(preds, items):
        if it.excluded_from_headline:
            continue
        n += 1
        if p == it.gold:
            correct += 1
        elif it.gold == "CSAT":
            fn += 1
        else:
            fp += 1
    return {
        "n": n,
        "acc": correct / n if n else 0.0,
        "solved_csat": fn,
        "refused_clean": fp,
    }


def score_ranking(ps: list[float], items: list[DevItem]) -> dict:
    """Metrics that stay alive under accuracy saturation."""
    pairs = [(p, it) for p, it in zip(ps, items) if not it.excluded_from_headline]
    if not pairs:
        return {"auc": None, "min_margin": None, "p10_margin": None,
                "mean_margin": None, "n": 0}
    margins = [decision_margin(p, it.gold) for p, it in pairs]
    margins_sorted = sorted(margins)
    k = max(0, int(math.ceil(0.1 * len(margins_sorted))) - 1)
    labels = [it.gold for _, it in pairs]
    scores = [p for p, _ in pairs]
    return {
        "n": len(pairs),
        "auc": auc_binary(scores, labels),
        "min_margin": margins_sorted[0],
        "p10_margin": margins_sorted[k],
        "mean_margin": sum(margins) / len(margins),
        "n_wrong_side": sum(1 for m in margins if m < 0),
    }


def fmt_acc(name: str, s: dict, note: str = "") -> str:
    return (f"| {name:<28} | {s['acc']*100:5.1f}% | {s['solved_csat']:^9} | "
            f"{s['refused_clean']:^10} | {s['n']:^5} | {note} |")


def fmt_rank(name: str, r: dict, note: str = "") -> str:
    auc = "  -  " if r["auc"] is None else f"{r['auc']*100:5.1f}%"
    mn = "  -  " if r["min_margin"] is None else f"{r['min_margin']:+.3f}"
    p10 = "  -  " if r["p10_margin"] is None else f"{r['p10_margin']:+.3f}"
    mean = "  -  " if r["mean_margin"] is None else f"{r['mean_margin']:+.3f}"
    return (f"| {name:<28} | {auc:^6} | {mn:^8} | {p10:^8} | {mean:^8} | "
            f"{r.get('n_wrong_side', 0):^5} | {note} |")


# --------------------------------------------------------------- pipeline
def build_bundles(items: list[DevItem], enc: EncoderVoter, knn):
    bundles = []
    rule_ps = []
    for it in items:
        rule_p, _ = rule_score(it.text)
        rule_ps.append(rule_p)
        enc_p = None
        if getattr(enc, "model", None) is not None:
            v = enc.vote(it.text)
            enc_p = None if v.abstained else float(v.p_csat)
        ex = heuristic_extract(it.text)
        oov_extra = out_of_curriculum(ex.required_concepts, it.text)
        if not ex.required_concepts and oov_extra:
            ex.required_concepts = list(oov_extra)
        bundles.append(build_evidence(it.text, ex, encoder_p=enc_p, knn=knn))
    return bundles, rule_ps


def cv_stacker_preds(bundles, labels: list[str], folds: int, seed: int
                     ) -> tuple[list[float], list[str]]:
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    y = np.array([1 if g == "CSAT" else 0 for g in labels])
    ps = [0.5] * len(bundles)
    modes = ["unfit"] * len(bundles)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    folds = min(folds, n_pos, n_neg)
    if folds < 2:
        st = Stacker(model_path=Path("/nonexistent"))
        for i, b in enumerate(bundles):
            p, meta = st.predict_p(b)
            ps[i] = p
            modes[i] = str(meta.get("mode") or meta.get("gate") or "?")
        return ps, modes

    X = np.zeros((len(bundles), 1))  # placeholder for split only
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        st = Stacker(model_path=Path("/nonexistent"))
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            st.fit([bundles[i] for i in tr], [labels[i] for i in tr],
                   out=Path(td) / "s.joblib")
        for i in te:
            forced, reason = gate(bundles[i])
            if forced is not None:
                ps[i] = forced
                modes[i] = reason
                continue
            feats = bundles[i].to_features()
            x = np.array([[feats.get(n, 0.0) for n in st.feature_names]])
            try:
                ps[i] = float(st.pipe.predict_proba(x)[0][1])
                modes[i] = "cv_lr"
            except Exception:
                ps[i] = heuristic_p(bundles[i])
                modes[i] = "heuristic"
    return ps, modes


def evaluate(items: list[DevItem], *, folds: int, seed: int,
             title: str) -> list[str]:
    knn = get_default_index(rebuild=False)
    enc = EncoderVoter()
    enc_ok = getattr(enc, "model", None) is not None
    bundles, rule_ps = build_bundles(items, enc, knn)

    fixed_ps: list[float] = []
    live_counts = {k: 0 for k in FIXED_WEIGHTS}
    for b, rp in zip(bundles, rule_ps):
        ch = channel_scores(b, rp)
        for k, v in ch.items():
            if v is not None:
                live_counts[k] = live_counts.get(k, 0) + 1
        fixed_ps.append(fixed_weighted_p(ch))
    fixed_preds = ["CSAT" if p >= 0.5 else "NONCSAT" for p in fixed_ps]

    labels = [it.gold for it in items]
    stack_ps, modes = cv_stacker_preds(bundles, labels, folds, seed)
    stack_preds = ["CSAT" if p >= 0.5 else "NONCSAT" for p in stack_ps]

    gate_ps: list[float] = []
    n_gated = 0
    for b, fp in zip(bundles, fixed_ps):
        forced, _ = gate(b)
        if forced is not None:
            n_gated += 1
            gate_ps.append(forced)
        else:
            gate_ps.append(fp)
    gate_preds = ["CSAT" if p >= 0.5 else "NONCSAT" for p in gate_ps]

    rule_preds = ["CSAT" if p >= 0.5 else "NONCSAT" for p in rule_ps]
    knn_ps = []
    for b in bundles:
        ch = channel_scores(b, 0.5)
        knn_ps.append(ch["knn"] if ch["knn"] is not None else 0.5)
    knn_preds = ["CSAT" if p >= 0.5 else "NONCSAT" for p in knn_ps]

    methods = [
        ("rule only", rule_ps, rule_preds, "in-sample priors"),
        ("knn only", knn_ps, knn_preds, ""),
        ("fixed-weight avg", fixed_ps, fixed_preds, "in-sample weights"),
        ("gate then fixed-weight", gate_ps, gate_preds, "gating ablation"),
        ("stacker+gating (CV)", stack_ps, stack_preds, f"OOF folds={folds}"),
    ]

    head_a = (f"| {'aggregator':<28} | {'acc':^6} | {'CSAT 풀어버림':^9} | "
              f"{'정상문항 거절':^10} | {'n':^5} | note |")
    sep_a = "|" + "|".join(["-" * 30, "-" * 8, "-" * 11, "-" * 12, "-" * 7,
                            "-" * 8]) + "|"
    head_r = (f"| {'aggregator':<28} | {'AUC':^6} | {'minΔ':^8} | "
              f"{'p10Δ':^8} | {'meanΔ':^8} | {'wrong':^5} | note |")
    sep_r = "|" + "|".join(["-" * 30, "-" * 8, "-" * 10, "-" * 10, "-" * 10,
                            "-" * 7, "-" * 8]) + "|"

    lines = [
        f"## {title}",
        "",
        f"n={len(items)} graded={sum(1 for i in items if not i.excluded_from_headline)}  "
        f"FactChat=0  encoder={'ON' if enc_ok else 'OFF'}  "
        f"knn={'ON' if knn.ready else 'OFF'}  "
        f"channels={live_counts}  gated={n_gated}/{len(items)}",
        "",
        "Accuracy (threshold 0.5). On seed data, rule/fixed are **in-sample**; "
        "only stacker CV is out-of-fold — do not rank by acc alone.",
        "",
        head_a, sep_a,
    ]
    for name, ps, preds, note in methods:
        lines.append(fmt_acc(name, score_acc(preds, items), note))

    lines += [
        "",
        "Ranking / margin (alive even when acc saturates). "
        "Δ = signed distance from 0.5 toward gold; higher better.",
        "",
        head_r, sep_r,
    ]
    ranks = {}
    for name, ps, preds, note in methods:
        r = score_ranking(ps, items)
        ranks[name] = r
        lines.append(fmt_rank(name, r, note))

    # per-perturbation breakdown if domains carry |pert name
    pert_names = sorted({it.domain.split("|", 1)[1]
                         for it in items if "|" in it.domain})
    if pert_names:
        lines += ["", "### accuracy by perturbation (surface-signal attack)", ""]
        lines.append("| perturb | n | rule | fixed | stackerCV |")
        lines.append("|" + "---|" * 5)
        for pn in pert_names:
            idx = [i for i, it in enumerate(items)
                   if it.domain.endswith("|" + pn)]
            if not idx:
                continue
            sub = [items[i] for i in idx]
            def _acc(ps_all):
                preds = ["CSAT" if ps_all[i] >= 0.5 else "NONCSAT" for i in idx]
                return score_acc(preds, sub)["acc"]
            lines.append(
                f"| {pn} | {len(idx)} | {_acc(rule_ps)*100:.0f}% | "
                f"{_acc(fixed_ps)*100:.0f}% | {_acc(stack_ps)*100:.0f}% |")

    # disagreements
    disagree = [(it, fp, sp, m) for it, fp, sp, m in
                zip(items, fixed_preds, stack_preds, modes) if fp != sp]
    lines += ["", f"disagreements fixed vs stacker: {len(disagree)}", ""]
    if disagree:
        lines.append("| id | domain | gold | fixed | stacker | mode |")
        lines.append("|" + "---|" * 6)
        for it, fp, sp, m in disagree[:40]:
            lines.append(
                f"| {it.id} | {it.domain} | {it.gold} | {fp} | {sp} | {m} |")

    # OOV probe
    lines += ["", "OOV / form-weak probe (margin, not just label)", ""]
    lines.append("| id | n_oov | fixed_p | stack_p | fixedΔ | stackΔ | gold |")
    lines.append("|" + "---|" * 7)
    shown = 0
    for it, b, fp, sp in zip(items, bundles, fixed_ps, stack_ps):
        if len(b.oov_concepts) >= 1 or "회계" in it.domain or "세무" in it.domain:
            lines.append(
                f"| {it.id} | {len(b.oov_concepts)} | {fp:.2f} | {sp:.2f} | "
                f"{decision_margin(fp, it.gold):+.2f} | "
                f"{decision_margin(sp, it.gold):+.2f} | {it.gold} |")
            shown += 1
            if shown >= 25:
                break

    # honest verdict
    r_fixed = ranks["fixed-weight avg"]
    r_stack = ranks["stacker+gating (CV)"]
    a_fixed = score_acc(fixed_preds, items)
    a_stack = score_acc(stack_preds, items)
    lines += ["", "### reading"]
    if a_fixed["acc"] >= 0.99 and a_stack["acc"] >= 0.99:
        lines.append(
            "Accuracy saturated on both sides — **cannot rank strategies**. "
            "Compare AUC / minΔ / p10Δ (and --perturb) instead.")
    auc_f, auc_s = r_fixed.get("auc"), r_stack.get("auc")
    if auc_f is not None and auc_s is not None:
        lines.append(
            f"AUC fixed={auc_f:.3f} vs stackerCV={auc_s:.3f}; "
            f"minΔ fixed={r_fixed['min_margin']:+.3f} vs "
            f"stackerCV={r_stack['min_margin']:+.3f}.")
        if auc_s > auc_f + 0.02 or (r_stack["min_margin"] or -1) > (
                r_fixed["min_margin"] or -1) + 0.05:
            lines.append(
                "Stacker/gating shows **better separation or safer margins** "
                "on ranking metrics — keep the evidence axis.")
        elif auc_f > auc_s + 0.02 and (r_fixed["min_margin"] or -1) > (
                r_stack["min_margin"] or -1) + 0.05:
            lines.append(
                "Fixed-weight looks stronger on ranking metrics here; "
                "still not a B-axis rejection until a non-saturated hard set.")
        else:
            lines.append(
                "Ranking metrics close — **unknown**, not a rejection of B.")
    if not enc_ok:
        lines.append("NOTE: encoder weights missing.")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+",
                    default=[str(ROOT / "eval" / "devset.jsonl")])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perturb", action="store_true",
                    help="expand graded items × surface-signal attacks "
                         "(drop points, choice glyphs, meta prefix, …)")
    ap.add_argument("--md", default="")
    args = ap.parse_args()

    # warm knn once
    get_default_index(rebuild=True)

    base = load_items(args.data)
    if not base:
        raise SystemExit("no items")

    all_lines: list[str] = [
        "# local aggregation report (FactChat=0)",
        "",
        "rule/fixed accuracy on seed data is **in-sample** (hand priors). "
        "stacker CV is **out-of-fold**. Saturated accuracy ≠ strategy ranking.",
        "",
    ]

    all_lines += evaluate(
        base, folds=args.folds, seed=args.seed,
        title="seed set (as written)",
    )

    if args.perturb:
        pert = expand_perturbations(base)
        print(f"perturbations: {len(pert)} from "
              f"{sum(1 for i in base if not i.excluded_from_headline)} graded "
              f"× up to {len(PERTURBERS)} attacks", file=sys.stderr)
        all_lines += ["", "---", ""]
        all_lines += evaluate(
            pert, folds=args.folds, seed=args.seed,
            title="perturbed set (surface-signal robustness)",
        )
        all_lines += [
            "",
            "Perturbations are synthetic: they answer 'how much do we lean on "
            "surface form?', not hidden-test accuracy. Next: real near-boundary "
            "items (공무원 국어, 토익↔수능 영어, …).",
        ]

    out = "\n".join(all_lines)
    print(out)
    if args.md:
        Path(args.md).write_text(out + "\n", encoding="utf-8")
        print(f"saved {args.md}", file=sys.stderr)


if __name__ == "__main__":
    main()
