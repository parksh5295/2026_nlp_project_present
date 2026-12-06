"""Append Paddle-OCR image standins onto train_sample_300.jsonl (keep ablations).

Default: **keep** existing ``paddle_ocr`` rows and top up **NONCSAT** OCR
from ``train_pool`` / ``holdout_remainder`` / ``pool`` (frozen ids skipped).

    python train/add_train_ocr_standins.py              # NON top-up
    python train/add_train_ocr_standins.py --n-non 24
    python train/add_train_ocr_standins.py --replace-ocr --n 45  # old rebuild
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.ocr import image_to_text, make_reader  # noqa: E402
from csatgate.paths import resolve_image  # noqa: E402
from train.make_frozen_eval import _slot_of, subject_canon  # noqa: E402
from train.make_train_sample_300 import _source_blocked  # noqa: E402

TRAIN = ROOT / "data" / "train_sample_300.jsonl"
POOL = ROOT / "data" / "train_pool.jsonl"
FULL_POOL = ROOT / "data" / "pool.jsonl"
HOLDOUT = ROOT / "data" / "holdout_remainder.jsonl"
FROZEN = ROOT / "data" / "frozen_eval.jsonl"
MANIFEST = ROOT / "data" / "TRAIN_SAMPLE_300.md"
VERSION = "v7_ocr_non_topup"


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


def _is_image(row: dict) -> bool:
    return (row.get("type") or "").lower() == "image" or bool(
        row.get("image_path") or row.get("image_path_rel")
    )


def _as_ocr_standin(r: dict, text: str, dt: float) -> dict:
    out = dict(r)
    out["train_sample_version"] = VERSION
    out["only_txt_role"] = "image_ocr_standin"
    out["orig_type"] = "image"
    out["type"] = "text"
    out["standin_kind"] = "paddle_ocr"
    out["pdf_clip_text"] = (r.get("text") or r.get("ocr_text") or "")
    out["text"] = text
    out["ocr_text"] = text
    out["ocr_sec"] = round(dt, 2)
    out["subject_canon"] = subject_canon(out)
    out["frozen_slot"] = _slot_of(out) or out.get("frozen_slot")
    return out


def _collect_cands(
    *,
    frozen_ids: set[str],
    skip_ids: set[str],
    gold: str | None,
) -> list[dict]:
    seen: set[str] = set()
    cands: list[dict] = []
    for path in (POOL, HOLDOUT, FULL_POOL):
        for r in _load(path):
            rid = r.get("id")
            if not rid or rid in seen:
                continue
            if not _is_image(r):
                continue
            if rid in frozen_ids or rid in skip_ids:
                continue
            if gold is not None and r.get("gold") != gold:
                continue
            if _source_blocked(r):
                continue
            if resolve_image(r) is None:
                continue
            seen.add(rid)
            cands.append(r)
    return cands


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-non", type=int, default=24, help="target NONCSAT paddle_ocr count")
    ap.add_argument("--n-csat", type=int, default=0, help="extra CSAT OCR to add (0=none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-chars", type=int, default=40)
    ap.add_argument(
        "--replace-ocr",
        action="store_true",
        help="drop all paddle_ocr and rebuild (legacy CSAT-first --n)",
    )
    ap.add_argument("--n", type=int, default=45, help="only with --replace-ocr")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train = _load(TRAIN)
    frozen_ids = {r["id"] for r in _load(FROZEN)}

    if args.replace_ocr:
        kept_ocr: list[dict] = []
        base = [r for r in train if r.get("standin_kind") != "paddle_ocr"]
        skip_ids = {r["id"] for r in base}
        cands = _collect_cands(frozen_ids=frozen_ids, skip_ids=skip_ids, gold=None)
        rng.shuffle(cands)
        cands.sort(key=lambda r: 0 if r.get("gold") == "CSAT" else 1)
        need_n = args.n
    else:
        kept_ocr = [r for r in train if r.get("standin_kind") == "paddle_ocr"]
        base = [r for r in train if r.get("standin_kind") != "paddle_ocr"]
        skip_ids = {r["id"] for r in train}
        n_non_have = sum(1 for r in kept_ocr if r.get("gold") == "NONCSAT")
        need_n = max(0, args.n_non - n_non_have)
        print(
            f"keep paddle_ocr={len(kept_ocr)} "
            f"(CSAT={sum(1 for r in kept_ocr if r.get('gold')=='CSAT')} "
            f"NON={n_non_have}); add NON≤{need_n} CSAT≤{args.n_csat}",
            flush=True,
        )
        cands = _collect_cands(
            frozen_ids=frozen_ids, skip_ids=skip_ids, gold="NONCSAT",
        )
        rng.shuffle(cands)
        cands.sort(
            key=lambda r: (
                0 if "geomjeong" in str(r.get("source") or "") else 1,
                str(r.get("id") or ""),
            )
        )

    print(f"candidates={len(cands)} take≤{need_n}", flush=True)
    if need_n == 0 and not args.replace_ocr and args.n_csat == 0:
        merged = base + kept_ocr
        for r in merged:
            r["train_sample_version"] = VERSION
        _write(TRAIN, merged)
        print("nothing to OCR; wrote version bump only")
        return

    reader = make_reader()
    added: list[dict] = []

    if args.replace_ocr:
        for r in cands:
            if len(added) >= args.n:
                break
            img = resolve_image(r)
            assert img is not None
            t0 = time.perf_counter()
            text = image_to_text(img, reader).strip()
            dt = time.perf_counter() - t0
            if len(text) < args.min_chars:
                print(f"  skip short {r['id']} len={len(text)}", flush=True)
                continue
            added.append(_as_ocr_standin(r, text, dt))
            print(
                f"[{len(added)}/{args.n}] {r['id']} gold={r.get('gold')} "
                f"{dt:.1f}s len={len(text)}",
                flush=True,
            )
        kept_ocr = []
    else:
        for r in cands:
            if len(added) >= need_n:
                break
            img = resolve_image(r)
            assert img is not None
            t0 = time.perf_counter()
            text = image_to_text(img, reader).strip()
            dt = time.perf_counter() - t0
            if len(text) < args.min_chars:
                print(f"  skip short {r['id']} len={len(text)}", flush=True)
                continue
            added.append(_as_ocr_standin(r, text, dt))
            print(
                f"[NON {len(added)}/{need_n}] {r['id']} src={r.get('source')} "
                f"{dt:.1f}s len={len(text)}",
                flush=True,
            )
        if args.n_csat > 0:
            csat_cands = _collect_cands(
                frozen_ids=frozen_ids,
                skip_ids=skip_ids | {a["id"] for a in added},
                gold="CSAT",
            )
            rng.shuffle(csat_cands)
            n_csat_add = 0
            for r in csat_cands:
                if n_csat_add >= args.n_csat:
                    break
                img = resolve_image(r)
                assert img is not None
                t0 = time.perf_counter()
                text = image_to_text(img, reader).strip()
                dt = time.perf_counter() - t0
                if len(text) < args.min_chars:
                    print(f"  skip short {r['id']} len={len(text)}", flush=True)
                    continue
                added.append(_as_ocr_standin(r, text, dt))
                n_csat_add += 1
                print(
                    f"[CSAT {n_csat_add}/{args.n_csat}] {r['id']} "
                    f"{dt:.1f}s len={len(text)}",
                    flush=True,
                )

    for r in base:
        r["train_sample_version"] = VERSION
    for r in kept_ocr:
        r["train_sample_version"] = VERSION
    merged = base + kept_ocr + added
    _write(TRAIN, merged)
    sha = hashlib.sha256(TRAIN.read_bytes()).hexdigest()
    gold = Counter(r["gold"] for r in merged)
    kinds = Counter(r.get("standin_kind") or "core" for r in merged)
    ocr = [r for r in merged if r.get("standin_kind") == "paddle_ocr"]
    ocr_g = Counter(r["gold"] for r in ocr)
    ocr_src = Counter(r.get("source") for r in ocr)
    print(f"wrote {TRAIN} n={len(merged)} gold={dict(gold)} kinds={dict(kinds)}")
    print(f"paddle_ocr gold={dict(ocr_g)} sources={dict(ocr_src)}")
    print(f"sha256={sha}")

    MANIFEST.write_text(
        "\n".join(
            [
                f"# TRAIN_SAMPLE ({VERSION})",
                "",
                f"n=**{len(merged)}** (prior sample **+** OCR standins).",
                f"Gold: `{dict(gold)}`.",
                f"paddle_ocr: `{dict(ocr_g)}` sources=`{dict(ocr_src)}`.",
                "",
                f"- file: `data/train_sample_300.jsonl`",
                f"- SHA256: `{sha}`",
                f"- rebuild: `python train/add_train_ocr_standins.py --n-non {args.n_non}`",
                "",
                "## Why OCR NON top-up",
                "",
                "Frozen OCR standin is CSAT-heavy in text shape; without NONCSAT "
                "OCR rows, LR learns OCR≈CSAT (FP on 검정고시/CPA images).",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
