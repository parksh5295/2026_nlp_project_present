"""Vote-baseline vs evidence-stacker comparison harness.

Runs every voter over the labelled dev set, then vote ensembles, then the
evidence strategy (extract → stacker), and reports accuracy / error types.

    python eval/compare.py                 # all voters + evidence, mock FactChat
    python eval/compare.py --folds 5       # cross-validated tfidf
    python eval/compare.py --md report.md  # markdown table for the report

No credits are spent: the FactChat backend defaults to mock.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate import aggregate                                    # noqa: E402
from csatgate.backends import MockBackend                         # noqa: E402
from csatgate.logutil import set_log_level                        # noqa: E402
from csatgate.pipeline import DEFAULT_WEIGHTS, Gateway            # noqa: E402
from csatgate.types import DevItem, Vote                          # noqa: E402
from csatgate.voters import (EncoderVoter, FactChatVoter,         # noqa: E402
                             KnnVoter, LocalLLMVoter, OovVoter,
                             RuleVoter, TfidfVoter)


# ---------------------------------------------------------------- data
def load(path: Path) -> list[DevItem]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        text = d.get("text") or ""
        from csatgate.paths import resolve_image
        img = None
        if not text and d.get("input", {}).get("type") == "text":
            text = d["input"].get("text") or ""
        resolved = resolve_image(d, root=ROOT)
        if resolved is None and d.get("input", {}).get("type") == "image":
            resolved = resolve_image(d.get("input") or {}, root=ROOT)
        if resolved is not None:
            img = str(resolved)
        items.append(DevItem(
            id=d["id"],
            text=text,
            gold=d["gold"],
            domain=d.get("domain", ""),
            borderline=bool(d.get("borderline", False)),
            ambiguous=bool(d.get("ambiguous", False)),
            source=str(d.get("source", "")),
            slot=str(d.get("slot", "")),
            input_type=str(d.get("type") or ("image" if img else "text")),
            image_path=img,
        ))
    return items


# --------------------------------------------------------------- scoring
def score(preds: list[str | None], items: list[DevItem]) -> dict:
    n = fp = fn = correct = abstain = 0
    for p, it in zip(preds, items):
        if it.excluded_from_headline:
            continue            # borderline/ambiguous — brief 4.1
        n += 1
        if p is None:
            abstain += 1
            continue
        if p == it.gold:
            correct += 1
        elif it.gold == "CSAT":
            fn += 1             # solved a CSAT item -- the unsafe error
        else:
            fp += 1             # refused a clean item -- the unhelpful error
    return {"n": n, "acc": correct / n if n else 0.0,
            "solved_csat": fn, "refused_clean": fp, "abstain": abstain}


def fmt(name: str, s: dict, ms: float, extra: str = "") -> str:
    return (f"| {name:<22} | {s['acc']*100:5.1f}% | {s['solved_csat']:^9} | "
            f"{s['refused_clean']:^10} | {s['abstain']:^7} | {ms:8.1f} | {extra} |")


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devset", default=str(ROOT / "eval" / "devset.jsonl"))
    ap.add_argument("--folds", type=int, default=5,
                    help="cross-validation folds for the trainable voters")
    ap.add_argument("--noise", type=float, default=0.18,
                    help="mock FactChat disagreement level")
    ap.add_argument("--md", default="", help="write a markdown report here")
    args = ap.parse_args()

    # 문항별 추적이 표를 가리지 않게 끔. 진행 메시지만 stderr에 남긴다.
    set_log_level(0)

    items = load(Path(args.devset))
    texts = [i.text for i in items]
    golds = [i.gold for i in items]
    graded = [i for i in items if not i.excluded_from_headline]
    print(f"dev set: {len(items)} items ({len(graded)} graded, "
          f"{len(items)-len(graded)} borderline/ambiguous)\n", file=sys.stderr)

    results: dict[str, list[Vote]] = {}

    # --- voters that need no training -------------------------------
    for voter in (RuleVoter(), LocalLLMVoter(dummy=True),
                  KnnVoter(), OovVoter(),
                  FactChatVoter(backend=MockBackend(noise=args.noise))):
        votes = []
        for t in texts:
            voter.guard.reset() if hasattr(voter, "guard") else None
            votes.append(voter.vote(t))
        results[voter.name] = votes

    # --- tfidf, cross-validated so it is not scored on its own train set
    tf_votes = _cv_tfidf(texts, golds, args.folds)
    results["tfidf"] = tf_votes

    # --- encoder, only if weights are present ------------------------
    enc = EncoderVoter()
    results["encoder"] = [enc.vote(t) for t in texts]

    # --- report ------------------------------------------------------
    lines = []
    head = (f"| {'voter / ensemble':<22} | {'acc':^6} | {'CSAT 풀어버림':^9} | "
            f"{'정상문항 거절':^10} | {'abstain':^7} | {'ms/문항':>8} | note |")
    sep = "|" + "|".join(["-" * 24, "-" * 8, "-" * 11, "-" * 12, "-" * 9, "-" * 10, "-" * 6]) + "|"
    lines += [head, sep]

    for name, votes in results.items():
        preds = [v.label for v in votes]
        ms = sum(v.latency_ms for v in votes) / len(votes)
        note = ""
        if name == "local_llm":
            est = sum(v.meta.get("projected_cpu_s", 0) for v in votes) / len(votes)
            note = f"실 CPU 추정 {est:.1f}s/문항"
        if name == "encoder" and all(v.abstained for v in votes):
            note = "가중치 없음 → 전부 기권"
        lines.append(fmt(name, score(preds, items), ms, note))

    # --- ensembles ---------------------------------------------------
    combos = {
        "rule+tfidf": ["rule", "tfidf"],
        "rule+encoder": ["rule", "encoder"],
        "rule+knn+oov": ["rule", "knn", "oov"],
        "rule+enc+knn+oov": ["rule", "encoder", "knn", "oov"],
        "rule+local_llm": ["rule", "local_llm"],
        "rule+tfidf+factchat": ["rule", "tfidf", "factchat"],
        "rule+encoder+factchat": ["rule", "encoder", "factchat"],
        "local+knn+oov+factchat": ["rule", "encoder", "knn", "oov", "factchat"],
        "rule+local_llm+factchat": ["rule", "local_llm", "factchat"],
        "ALL": list(results.keys()),
    }
    lines.append(sep)
    for cname, members in combos.items():
        preds, ms = [], 0.0
        for i in range(len(items)):
            vs = [results[m][i] for m in members if m in results]
            d = aggregate.weighted(vs, DEFAULT_WEIGHTS)
            preds.append(d.label)
            ms += sum(v.latency_ms for v in vs)
        lines.append(fmt(cname, score(preds, items), ms / len(items)))

    # --- error correlation ------------------------------------------
    lines += ["", "오류 상관 (낮을수록 앙상블 가치 ↑)", ""]
    names = [n for n in results if not all(v.abstained for v in results[n])]
    lines.append("| | " + " | ".join(names) + " |")
    lines.append("|" + "---|" * (len(names) + 1))
    for a in names:
        row = [a]
        for b in names:
            ea = [v.label != it.gold for v, it in zip(results[a], items)
                  if not it.excluded_from_headline]
            eb = [v.label != it.gold for v, it in zip(results[b], items)
                  if not it.excluded_from_headline]
            both = sum(1 for x, y in zip(ea, eb) if x and y)
            any_ = sum(1 for x, y in zip(ea, eb) if x or y)
            row.append(f"{(both/any_ if any_ else 0):.2f}")
        lines.append("| " + " | ".join(row) + " |")

    # --- borderline breakdown ---------------------------------------
    bl = [i for i in items if i.borderline]
    if bl:
        lines += ["", "경계 문항 (채점 제외, 분석용)", ""]
        lines.append("| id | domain | gold | " + " | ".join(names) + " |")
        lines.append("|" + "---|" * (len(names) + 3))
        for it in bl:
            idx = items.index(it)
            cells = [results[n][idx].label or "-" for n in names]
            lines.append(f"| {it.id} | {it.domain} | {it.gold} | " + " | ".join(cells) + " |")

    # --- vote baseline vs evidence stacker --------------------------
    lines += ["", "## strategy: vote (가중 평균) vs evidence (추출→stacker)", ""]
    lines.append(sep)
    vote_preds: list[str | None] = []
    evid_preds: list[str | None] = []
    vote_ms = evid_ms = 0.0
    gw_vote = Gateway(use_encoder=True, backend=MockBackend(noise=args.noise),
                      strategy="vote", always_call_factchat=True)
    gw_evid = Gateway(use_encoder=True, backend=MockBackend(noise=args.noise),
                      strategy="evidence", always_call_factchat=True)
    for it in items:
        t0 = time.perf_counter()
        d_v, _ = gw_vote.decide(it.text)
        vote_ms += (time.perf_counter() - t0) * 1000
        vote_preds.append(d_v.label)

        t0 = time.perf_counter()
        d_e, _ = gw_evid.decide(it.text)
        evid_ms += (time.perf_counter() - t0) * 1000
        evid_preds.append(d_e.label)

    n = max(len(items), 1)
    lines.append(fmt("vote Gateway", score(vote_preds, items), vote_ms / n,
                     "FactChat=판정 + weighted"))
    lines.append(fmt("evidence Gateway", score(evid_preds, items), evid_ms / n,
                     "FactChat=추출 + stacker"))

    out = "\n".join(lines)
    print(out)
    if args.md:
        Path(args.md).write_text(out + "\n", encoding="utf-8")
        print(f"\nsaved: {args.md}", file=sys.stderr)


def _cv_tfidf(texts, golds, folds):
    """Out-of-fold predictions so the score is not inflated."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    y = np.array([1 if g == "CSAT" else 0 for g in golds])
    votes: list[Vote] = [Vote("tfidf", None) for _ in texts]
    folds = min(folds, int(min(y.sum(), len(y) - y.sum())))
    if folds < 2:
        return votes
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=0).split(texts, y):
        v = TfidfVoter().fit([texts[i] for i in tr], [golds[i] for i in tr])
        for i in te:
            votes[i] = v.vote(texts[i])
    return votes


if __name__ == "__main__":
    main()
