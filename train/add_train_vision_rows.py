"""Append FactChat-vision (+ optional SA choice-ablate) onto train_sample.

Keeps text/OCR/ablate rows. Vision clones come from ``paddle_ocr`` plus
optional pool top-ups. Holdout-safe **new CSAT math-SA images are exhausted**,
so ``--sa-ablate`` adds ``fmt=없음``-style twins from in-train CSAT cores with
question numbers in 22–30 (feeds ``no_choice_and_short_answer``).

    python train/add_train_vision_rows.py
    python train/add_train_vision_rows.py --extra-non 24 --sa-ablate 20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.paths import resolve_image, to_repo_rel  # noqa: E402
from csatgate.qnum import ablate_choice_lines, parse_question_number  # noqa: E402
from train.add_train_ocr_standins import _collect_cands  # noqa: E402
from train.make_frozen_eval import _slot_of, subject_canon  # noqa: E402

TRAIN = ROOT / "data" / "train_sample_300.jsonl"
FROZEN = ROOT / "data" / "frozen_eval.jsonl"
MANIFEST = ROOT / "data" / "TRAIN_SAMPLE_300.md"
VERSION = "v9_vision_sa_ablate"
_QN_IN_ID = re.compile(r"_q(\d+)")


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def _qn_of(row: dict) -> int | None:
    q = parse_question_number(row.get("text") or "")
    if q is not None:
        return q
    m = _QN_IN_ID.search(str(row.get("id") or ""))
    return int(m.group(1)) if m else None


def _as_vision(r: dict, *, new_id: str | None = None) -> dict:
    out = dict(r)
    rid = str(r.get("id") or "")
    out["id"] = new_id or (rid if rid.endswith("__vision") else f"{rid}__vision")
    out["train_sample_version"] = VERSION
    out["type"] = "image"
    out["orig_type"] = "image"
    out.pop("only_txt_role", None)
    out["standin_kind"] = "factchat_vision"
    out["subject_canon"] = subject_canon(out)
    slot = _slot_of(out) or out.get("frozen_slot") or out.get("train_slot")
    if slot:
        out["train_slot"] = slot
        out["frozen_slot"] = slot
    img = resolve_image(out, root=ROOT)
    if img is None:
        raise FileNotFoundError(f"no image for {rid}")
    out["image_path"] = to_repo_rel(img, root=ROOT)
    return out


def _as_sa_ablate(r: dict) -> dict | None:
    text = r.get("text") or ""
    ablated = ablate_choice_lines(text)
    if len(ablated) < 40:
        return None
    out = dict(r)
    rid = str(r.get("id") or "")
    out["id"] = f"{rid}__ablate_sa"
    out["train_sample_version"] = VERSION
    out["type"] = "text"
    out["only_txt_role"] = "image_ocr_standin"
    out["standin_kind"] = "choice_ablate_sa"
    out["text"] = ablated
    out["subject_canon"] = subject_canon(out)
    slot = _slot_of(out) or out.get("frozen_slot") or out.get("train_slot") or "csat_kice"
    out["train_slot"] = slot
    out["frozen_slot"] = slot
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--from-paddle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="clone existing paddle_ocr rows → vision (default on)",
    )
    ap.add_argument("--extra-non", type=int, default=24, help="extra NONCSAT images")
    ap.add_argument("--extra-csat", type=int, default=0, help="extra CSAT images (pool often empty)")
    ap.add_argument(
        "--sa-ablate",
        type=int,
        default=20,
        help="add choice-ablated twins for in-train CSAT with qn in 22–30",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train = _load(TRAIN)
    if not train:
        raise SystemExit(f"missing {TRAIN}")
    frozen_ids = {r["id"] for r in _load(FROZEN)}

    # Drop previous vision / SA-ablate appends (idempotent rebuild).
    base = [
        r for r in train
        if r.get("standin_kind") not in ("factchat_vision", "choice_ablate_sa")
    ]
    existing_ids = {str(r.get("id") or "") for r in base}
    base_ids = {
        i.removesuffix("__vision").removesuffix("__ablate").removesuffix("__ablate_sa")
        for i in existing_ids
    }

    added: list[dict] = []

    if args.from_paddle:
        paddle = [r for r in base if r.get("standin_kind") == "paddle_ocr"]
        for r in paddle:
            vid = f"{r['id']}__vision"
            if vid in existing_ids:
                continue
            if resolve_image(r, root=ROOT) is None:
                print(f"skip no file {r['id']}", file=sys.stderr)
                continue
            added.append(_as_vision(r, new_id=vid))
        print(f"from paddle_ocr → vision: {sum(1 for a in added if a.get('standin_kind')=='factchat_vision')}", flush=True)

    skip = frozen_ids | base_ids | {
        str(a["id"]).removesuffix("__vision") for a in added
    }

    def _topup(gold: str, n: int, label: str) -> None:
        if n <= 0:
            return
        cands = _collect_cands(frozen_ids=frozen_ids, skip_ids=skip, gold=gold)
        rng.shuffle(cands)
        # Prefer math short-answer-looking CSAT crops when available.
        if gold == "CSAT":
            cands.sort(
                key=lambda r: (
                    0 if (q := _qn_of(r)) and 22 <= q <= 30 else 1,
                    str(r.get("id") or ""),
                )
            )
        got = 0
        for r in cands:
            if got >= n:
                break
            rid = str(r["id"])
            if rid in skip:
                continue
            try:
                row = _as_vision(r)
            except FileNotFoundError:
                continue
            added.append(row)
            skip.add(rid)
            got += 1
        print(f"extra {label}: {got}/{n} (pool cand={len(cands)})", flush=True)

    _topup("NONCSAT", args.extra_non, "NONCSAT")
    _topup("CSAT", args.extra_csat, "CSAT")

    sa_added = 0
    if args.sa_ablate > 0:
        cores = [
            r for r in base
            if r.get("gold") == "CSAT"
            and r.get("only_txt_role") == "core_text"
            and (r.get("type") or "text") == "text"
        ]
        scored: list[tuple[int, dict]] = []
        for r in cores:
            q = _qn_of(r)
            if not (q and 22 <= q <= 30):
                continue
            aid = f"{r['id']}__ablate_sa"
            if aid in existing_ids:
                continue
            mathish = 0 if (
                "수학" in str(r.get("id") or "")
                or "수학" in (r.get("text") or "")[:120]
                or r.get("subject_canon") == "수학"
            ) else 1
            scored.append((mathish, r))
        scored.sort(key=lambda t: (t[0], str(t[1].get("id") or "")))
        for _, r in scored:
            if sa_added >= args.sa_ablate:
                break
            row = _as_sa_ablate(r)
            if row is None:
                continue
            added.append(row)
            sa_added += 1
        print(
            f"SA choice-ablate: {sa_added}/{args.sa_ablate} "
            f"(holdout-safe new math-SA images=0; using in-train q22–30 cores)",
            flush=True,
        )

    for r in base:
        r["train_sample_version"] = VERSION
    merged = base + added
    _write(TRAIN, merged)
    sha = hashlib.sha256(TRAIN.read_bytes()).hexdigest()
    gold = Counter(r["gold"] for r in merged)
    kinds = Counter(r.get("standin_kind") or "core" for r in merged)
    print(f"wrote {TRAIN} n={len(merged)} gold={dict(gold)} kinds={dict(kinds)}")
    print(f"sha256={sha}")

    MANIFEST.write_text(
        "\n".join(
            [
                f"# TRAIN_SAMPLE ({VERSION})",
                "",
                f"n=**{len(merged)}** = text/OCR/ablate **+** vision "
                f"**+** SA ablate ({sa_added}).",
                f"Gold: `{dict(gold)}`. kinds: `{dict(kinds)}`.",
                "",
                f"- file: `data/train_sample_300.jsonl`",
                f"- SHA256: `{sha}`",
                f"- rebuild: `python train/add_train_vision_rows.py "
                f"--extra-non {args.extra_non} --sa-ablate {args.sa_ablate}`",
                "",
                "## Notes",
                "",
                "- New holdout-safe CSAT math-SA **images** are exhausted → "
                  "SA signal via `choice_ablate_sa` (q22–30, choices stripped).",
                "- Vision extract prompt bumped to VISION5 (point_label / qn).",
                "",
                "## Cache (server)",
                "",
                "```bash",
                "# probe ~10 FN images with new VISION5 prompt (~$0.005)",
                "python eval/probe_vision_point_label.py --mode real --max_calls 12",
                "",
                "# then full train vision + new SA ablate text",
                "cp .factchat_cache/extracts_train_sample_300_v8.jsonl \\",
                "   .factchat_cache/extracts_train_sample_300_v9.jsonl",
                "python eval/cache_extracts.py --mode real \\",
                "  --devset data/train_sample_300.jsonl \\",
                "  --filter standin_kind=factchat_vision \\",
                "  --out .factchat_cache/extracts_train_sample_300_v9.jsonl \\",
                "  --max_calls 100 --max_usd 0.20",
                "python eval/cache_extracts.py --mode real \\",
                "  --devset data/train_sample_300.jsonl \\",
                "  --filter standin_kind=choice_ablate_sa \\",
                "  --out .factchat_cache/extracts_train_sample_300_v9.jsonl \\",
                "  --max_calls 30 --max_usd 0.05",
                "```",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
