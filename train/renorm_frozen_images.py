"""Re-apply phone_normalize v3 onto existing frozen_eval image rows.

Uses **pool** source images (not the already-crushed frozen JPGs), writes
back to the same ``frozen_eval_images/frozen_XXXX_*.jpg`` paths, and updates
``image_aug`` in ``frozen_eval.jsonl`` (+ optional ``frozen_only_txt.jsonl``).

Does **not** change which items are in the frozen set.

    python train/renorm_frozen_images.py
    python train/renorm_frozen_images.py --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.paths import resolve_image, to_repo_rel  # noqa: E402
from train.phone_aug import phone_normalize  # noqa: E402

AUG_TAG = "phone_normalize_v3"


def _load(path: Path) -> list[dict]:
    return [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def _dump(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, default=ROOT / "data" / "frozen_eval.jsonl")
    ap.add_argument("--pool", type=Path, default=ROOT / "data" / "pool.jsonl")
    ap.add_argument(
        "--only-txt",
        type=Path,
        default=ROOT / "data" / "frozen_only_txt.jsonl",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all image rows")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    pool_by_id = {r["id"]: r for r in _load(args.pool) if r.get("id")}
    frozen = _load(args.frozen)

    n_ok = n_miss_pool = n_miss_src = n_skip = 0
    for r in frozen:
        if (r.get("type") or "text") != "image":
            continue
        if args.limit and n_ok >= args.limit:
            break
        rid = r.get("id")
        pool_row = pool_by_id.get(rid)
        if pool_row is None:
            n_miss_pool += 1
            print(f"[miss pool] {rid}", file=sys.stderr)
            continue
        src = resolve_image(pool_row, root=ROOT)
        if src is None:
            n_miss_src += 1
            print(f"[miss src] {rid}", file=sys.stderr)
            continue
        # Keep existing frozen dest path when present; else invent stable name.
        dest_rel = r.get("image_path_rel") or r.get("image_path")
        if dest_rel:
            dest = ROOT / str(dest_rel)
        else:
            dest = (
                ROOT
                / "data"
                / "frozen_eval_images"
                / f"frozen_renorm_{rid[:40]}.jpg"
            )
        try:
            dest = phone_normalize(src, dest, rng)
        except Exception as exc:
            n_skip += 1
            print(f"[skip] {rid}: {exc}", file=sys.stderr)
            continue
        rel = to_repo_rel(dest, root=ROOT)
        r["image_path"] = rel
        r["image_path_rel"] = rel
        r["image_aug"] = AUG_TAG
        n_ok += 1
        if n_ok % 20 == 0:
            print(f"… {n_ok} images", flush=True)

    _dump(args.frozen, frozen)
    print(
        f"wrote {args.frozen}  renormed={n_ok} "
        f"miss_pool={n_miss_pool} miss_src={n_miss_src} skip={n_skip}"
    )

    # Mirror image_path / image_aug onto frozen_only_txt standin rows (same ids).
    if args.only_txt.is_file():
        only = _load(args.only_txt)
        by_id = {
            r["id"]: r
            for r in frozen
            if (r.get("type") or "") == "image" and r.get("id")
        }
        n_sync = 0
        for r in only:
            src = by_id.get(r.get("id"))
            if not src:
                continue
            if r.get("image_path") or r.get("only_txt_role") == "image_ocr_standin":
                r["image_path"] = src.get("image_path")
                r["image_path_rel"] = src.get("image_path_rel")
                r["image_aug"] = src.get("image_aug")
                n_sync += 1
        _dump(args.only_txt, only)
        print(f"synced image paths on {n_sync} rows in {args.only_txt}")


if __name__ == "__main__":
    main()
