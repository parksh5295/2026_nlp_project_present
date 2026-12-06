"""Swap uncached frozen CSAT *text* rows for same-subject *images*.

Keeps slot / subject-bucket counts. Protects ids (or text_keys) already in
FactChat extract caches so paid rows are not discarded.

    python train/rebalance_frozen_images.py \\
        --protect-cache .factchat_cache/extracts.jsonl \\
        --target-csat-images 75

Pool limits (no 국어/영어/한국사 images): without 제2외국어 scans the CSAT
image ceiling is ~50. Pass --allow-foreign-images to fill toward 75.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.extract import FactChatExtractor  # noqa: E402
from train.make_frozen_eval import (  # noqa: E402
    CSAT_SUBJECT_QUOTAS,
    _csat_subject_bucket,
    _normalize_frozen_images,
    _sha256_file,
    _write_jsonl,
)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def _protected_ids(cache_paths: list[Path], frozen: list[dict]) -> set[str]:
    """Ids whose extract is already paid-for (by id or text_key)."""
    key_to_id = {
        FactChatExtractor.text_key(r.get("text") or ""): str(r["id"])
        for r in frozen
        if r.get("id") and (r.get("text") or "").strip()
    }
    id_to_id = {str(r["id"]): str(r["id"]) for r in frozen if r.get("id")}
    out: set[str] = set()
    for path in cache_paths:
        if not path.is_file():
            print(f"[skip missing cache] {path}", file=sys.stderr)
            continue
        n = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            iid = row.get("id")
            if iid and str(iid) in id_to_id:
                out.add(str(iid))
                n += 1
                continue
            tk = row.get("text_key")
            if tk and tk in key_to_id:
                out.add(key_to_id[tk])
                n += 1
        print(f"[protect] {path.name}: matched {n} frozen ids", file=sys.stderr)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", default=str(ROOT / "data" / "frozen_eval.jsonl"))
    ap.add_argument("--pool", default=str(ROOT / "data" / "pool.jsonl"))
    ap.add_argument("--train", default=str(ROOT / "data" / "train_pool.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-csat-images", type=int, default=75,
                    help="desired image count inside csat_mopyeong (150)")
    ap.add_argument(
        "--allow-foreign-images", action="store_true",
        help="allow 제2외국어 images if still short of target",
    )
    ap.add_argument(
        "--protect-cache", action="append", default=[],
        help="extracts.jsonl to protect (repeatable)",
    )
    ap.add_argument(
        "--version-tag", default="v8_300_subject_balance_img",
    )
    args = ap.parse_args()
    rng = random.Random(args.seed)

    frozen = _load_jsonl(Path(args.frozen))
    pool = _load_jsonl(Path(args.pool))
    if not frozen or not pool:
        raise SystemExit("need frozen + pool")

    protect = _protected_ids(
        [Path(p) for p in args.protect_cache] or [
            ROOT / ".factchat_cache" / "extracts.jsonl",
        ],
        frozen,
    )
    print(f"[protect] total protected ids={len(protect)}", file=sys.stderr)

    csat_idx = [
        i for i, r in enumerate(frozen)
        if r.get("frozen_slot") == "csat_mopyeong"
    ]
    have_img = sum(
        1 for i in csat_idx
        if (frozen[i].get("type") or "text") == "image"
    )
    need = max(0, args.target_csat_images - have_img)
    print(
        f"[csat] images {have_img}/150 → target {args.target_csat_images} "
        f"(need +{need})",
        file=sys.stderr,
    )

    frozen_ids = {r["id"] for r in frozen}
    frozen_dg = {r.get("doc_group") for r in frozen}

    # Candidate images from pool, not already in frozen.
    by_subj_img: dict[str, list[dict]] = defaultdict(list)
    for r in pool:
        if r.get("gold") != "CSAT" or (r.get("type") or "text") != "image":
            continue
        if r["id"] in frozen_ids or r.get("doc_group") in frozen_dg:
            continue
        subj = _csat_subject_bucket(r)
        if subj == "제2외국어" and not args.allow_foreign_images:
            continue
        by_subj_img[subj].append(r)
    for subj in by_subj_img:
        rng.shuffle(by_subj_img[subj])

    # Swappable: CSAT text, not protected, prefer subjects with image supply.
    prefer = ["수학", "탐구", "직업", "국어", "영어", "한국사"]
    if args.allow_foreign_images:
        prefer.append("제2외국어")

    swappable: list[tuple[int, str]] = []
    for i in csat_idx:
        r = frozen[i]
        if (r.get("type") or "text") == "image":
            continue
        if str(r["id"]) in protect:
            continue
        subj = _csat_subject_bucket(r)
        if not by_subj_img.get(subj):
            continue
        swappable.append((i, subj))

    # Prefer subjects that still need images / have supply
    swappable.sort(
        key=lambda t: (
            prefer.index(t[1]) if t[1] in prefer else 99,
            rng.random(),
        )
    )

    swaps = 0
    replaced_ids: list[str] = []
    added_rows: list[dict] = []
    for i, subj in swappable:
        if swaps >= need:
            break
        if not by_subj_img[subj]:
            continue
        new = dict(by_subj_img[subj].pop())
        old = frozen[i]
        new["frozen_slot"] = "csat_mopyeong"
        new["frozen_version"] = args.version_tag
        # keep slot accounting; subject bucket unchanged by construction
        frozen[i] = new
        frozen_ids.add(new["id"])
        frozen_dg.add(new.get("doc_group"))
        replaced_ids.append(old["id"])
        added_rows.append(new)
        swaps += 1

    print(
        f"[swap] replaced {swaps} text→image "
        f"(subjects {Counter(_csat_subject_bucket(r) for r in added_rows)})",
        file=sys.stderr,
    )
    if swaps < need:
        print(
            f"[warn] short of target by {need - swaps}. "
            f"Pass --allow-foreign-images or lower --target-csat-images.",
            file=sys.stderr,
        )

    # Phone-normalize only newly added images; keep existing frozen image paths.
    new_only = [r for r in frozen if r.get("id") in {x["id"] for x in added_rows}]
    others = [r for r in frozen if r.get("id") not in {x["id"] for x in added_rows}]
    new_norm = _normalize_frozen_images(new_only, rng)
    # map back
    by_new = {r["id"]: r for r in new_norm}
    frozen = [
        by_new.get(r["id"], r) if r.get("id") in by_new else r
        for r in others + new_norm
    ]
    # restore stable order
    frozen.sort(key=lambda r: (r.get("frozen_slot", ""), r["id"]))
    for r in frozen:
        r["frozen_version"] = args.version_tag

    # Rebuild train: drop anything now in frozen ids / frozen-only sources handled upstream
    train = _load_jsonl(Path(args.train))
    drop = set(replaced_ids) | {r["id"] for r in added_rows}
    # train should not contain new frozen ids; may keep replaced text ids
    frozen_id_set = {r["id"] for r in frozen}
    # start from pool minus frozen
    train = [r for r in pool if r["id"] not in frozen_id_set]
    from train.make_frozen_eval import FROZEN_ONLY_SOURCES
    train = [
        r for r in train
        if str(r.get("source") or "") not in FROZEN_ONLY_SOURCES
    ]
    train.sort(key=lambda r: r["id"])

    frozen_path = Path(args.frozen)
    train_path = Path(args.train)
    _write_jsonl(frozen_path, frozen)
    _write_jsonl(train_path, train)
    digest = _sha256_file(frozen_path)

    csat = [r for r in frozen if r.get("frozen_slot") == "csat_mopyeong"]
    n_img = sum(1 for r in csat if (r.get("type") or "text") == "image")
    print(
        f"[done] csat images {n_img}/150 ({100 * n_img / 150:.1f}%)  "
        f"subjects {dict(Counter(_csat_subject_bucket(r) for r in csat))}",
        file=sys.stderr,
    )
    print(f"wrote {frozen_path} sha256={digest}", file=sys.stderr)
    print(f"wrote {train_path} n={len(train)}", file=sys.stderr)
    print(digest)


if __name__ == "__main__":
    main()
