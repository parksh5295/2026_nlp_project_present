"""Tear apart destet misclassifications (step 1 after group-CV).

Reproduces the held-out fold: train on everything except source==destet
(or on data/pool.jsonl only), then score eval/devset.jsonl.

    # server (matches pipeline):
    python eval/inspect_devset_errors.py --data data/pool.jsonl eval/devset.jsonl

    # encoder too (if models/encoder exists):
    python eval/inspect_devset_errors.py --data data/pool.jsonl eval/devset.jsonl --encoder
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.features import rule_score                                    # noqa: E402
from csatgate.logutil import set_log_level                                 # noqa: E402
from csatgate.voters import EncoderVoter, RuleVoter, TfidfVoter            # noqa: E402

set_log_level(0)


def load_jsonl(path: Path, default_source: str = "") -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        items.append({
            "id": d.get("id", f"row_{len(items)}"),
            "text": d["text"],
            "gold": d["gold"],
            "source": d.get("source") or default_source or path.stem,
            "domain": d.get("domain", ""),
            "borderline": bool(d.get("borderline", False)),
        })
    return items


def pred_label(p: float | None) -> str | None:
    if p is None:
        return None
    return "CSAT" if p >= 0.5 else "NONCSAT"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+",
                    default=[str(ROOT / "eval" / "devset.jsonl")])
    ap.add_argument("--devset", default=str(ROOT / "eval" / "devset.jsonl"))
    ap.add_argument("--encoder", action="store_true")
    args = ap.parse_args()

    all_items: list[dict] = []
    for p in args.data:
        path = Path(p)
        if not path.is_file():
            print(f"missing: {path}", file=sys.stderr)
            continue
        all_items.extend(load_jsonl(path))

    destet = load_jsonl(Path(args.devset), default_source="devset")
    # Force source tag for held-out match with train_encoder group-CV
    for it in destet:
        it["source"] = "devset"

    train = [it for it in all_items if it["source"] != "devset"]
    if not train:
        print(
            "pool/train empty — falling back to rule-only inspection "
            "(run on server with --data data/pool.jsonl …).",
            file=sys.stderr,
        )
        train = []

    voters: list[tuple[str, object]] = [("rule", RuleVoter())]
    if train:
        tf = TfidfVoter().fit(
            [it["text"] for it in train],
            [it["gold"] for it in train],
        )
        voters.append(("tfidf(held-out)", tf))
        print(f"trained tfidf on {len(train)} non-destet items", file=sys.stderr)
    else:
        # local fallback: whatever is on disk (NOT held-out — label clearly)
        disk = TfidfVoter()
        if disk.pipe is not None:
            voters.append(("tfidf(disk, NOT held-out)", disk))

    if args.encoder:
        enc = EncoderVoter()
        if enc.model is not None:
            voters.append(("encoder", enc))
        else:
            print("encoder unavailable", file=sys.stderr)

    print(f"\ndevset n={len(destet)}  "
          f"CSAT={sum(1 for i in destet if i['gold']=='CSAT')}  "
          f"NONCSAT={sum(1 for i in destet if i['gold']=='NONCSAT')}  "
          f"borderline={sum(1 for i in destet if i['borderline'])}\n")

    for vname, voter in voters:
        rows = []
        for it in destet:
            if hasattr(voter, "vote"):
                vote = voter.vote(it["text"])
                p = vote.p_csat
            else:
                p = None
            pred = pred_label(p)
            ok = pred == it["gold"]
            kind = "ok"
            if not ok and it["gold"] == "CSAT":
                kind = "CSAT_풀어버림"
            elif not ok and it["gold"] == "NONCSAT":
                kind = "정상문항_거절"
            elif pred is None:
                kind = "abstain"
            rows.append((kind, it, p, pred))

        n_ok = sum(1 for k, *_ in rows if k == "ok")
        n_fn = sum(1 for k, *_ in rows if k == "CSAT_풀어버림")
        n_fp = sum(1 for k, *_ in rows if k == "정상문항_거절")
        print("=" * 72)
        print(f"{vname}: acc={n_ok/len(rows):.1%}  "
              f"CSAT풀어버림={n_fn}  정상거절={n_fp}")
        print("-" * 72)
        print(f"{'kind':<14} {'id':<14} {'gold':<8} {'p':>5}  domain  preview")
        errs = [r for r in rows if r[0] != "ok"]
        show = errs if errs else rows
        for kind, it, p, pred in show:
            if kind == "ok" and errs:
                continue
            ps = f"{p:.2f}" if p is not None else "  —"
            preview = it["text"].replace("\n", " ")[:56]
            flag = " [border]" if it["borderline"] else ""
            print(f"{kind:<14} {it['id']:<14} {it['gold']:<8} {ps:>5}  "
                  f"{it['domain']}{flag}  {preview}")

        # rule features for CSAT_풀어버림 only
        fns = [r for r in rows if r[0] == "CSAT_풀어버림"]
        if fns and vname.startswith("rule"):
            print("\n  rule features on CSAT_풀어버림:")
            for _, it, p, _ in fns:
                _, feats = rule_score(it["text"])
                keep = {k: v for k, v in feats.items() if v}
                print(f"  - {it['id']}: p={p:.2f} {keep}")


if __name__ == "__main__":
    main()
