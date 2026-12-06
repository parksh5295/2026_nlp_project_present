"""Re-extract ~10 CSAT vision FN crops after point_label/qn prompt bump (VISION5).

Compares old mixed-cache fields vs new live extracts. Default ids = FN images
from the mixed frozen eval analysis.

    # dry list
    python eval/probe_vision_point_label.py --dry_run

    # paid (~$0.005)
    python eval/probe_vision_point_label.py --mode real --max_calls 12 --max_usd 0.02
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.backends import make_backend  # noqa: E402
from csatgate.extract import FactChatExtractor  # noqa: E402
from csatgate.paths import resolve_image, to_repo_rel  # noqa: E402
from eval.cache_extracts import run_cache  # noqa: E402

# CSAT image FNs from models/stacker.pred.csv (mixed vision eval).
DEFAULT_IDS = [
    "pool_img_csat_0041_q31",
    "pool_img_csat_0056_q7",
    "pool_img_csat_0064_q8",
    "pool_img_csat_0074_q4",
    "pool_img_csat_0099_q14",
    "pool_img_csat_0108_q30",
    "pool_img_csat_0123_q30",
    "pool_img_csat_0236_q19",
]

OLD_CACHE = ROOT / ".factchat_cache" / "extracts_frozen_mixed_v4.jsonl"
OUT = ROOT / ".factchat_cache" / "extracts_probe_pointlabel_v5.jsonl"
ITEMS = ROOT / "data" / "frozen_eval.jsonl"


def _load_by_id(path: Path) -> dict[str, dict]:
    by: dict[str, dict] = {}
    if not path.is_file():
        return by
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        iid = str(row.get("id") or "")
        if iid:
            by[iid] = row
    return by


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ids", nargs="*", default=DEFAULT_IDS)
    ap.add_argument("--items", type=Path, default=ITEMS)
    ap.add_argument("--old-cache", type=Path, default=OLD_CACHE)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--mode", default="mock")
    ap.add_argument("--max_calls", type=int, default=12)
    ap.add_argument("--max_usd", type=float, default=0.02)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    want = set(args.ids)
    items = [
        json.loads(l)
        for l in args.items.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    picked = [r for r in items if r.get("id") in want]
    missing = want - {r["id"] for r in picked}
    if missing:
        raise SystemExit(f"ids not in frozen_eval: {sorted(missing)}")

    for r in picked:
        img = resolve_image(r, root=ROOT)
        print(
            f"  {r['id']} type={r.get('type')} img="
            f"{to_repo_rel(img, root=ROOT) if img else None} "
            f"key={FactChatExtractor.image_key(str(img.resolve())) if img else None}",
            flush=True,
        )
        if img is None:
            raise SystemExit(f"missing image file for {r['id']}")

    if args.dry_run:
        print(f"dry_run n={len(picked)} → would write {args.out}")
        return

    # Fresh out — VISION5 keys will not hit old VISION4 rows.
    if args.out.is_file():
        args.out.unlink()

    os.environ.setdefault("FACTCHAT_MODE", args.mode)
    stats = run_cache(
        picked,
        args.out,
        mode=args.mode,
        max_calls=args.max_calls,
        max_usd=args.max_usd,
    )
    print("cache stats", stats, flush=True)

    old = _load_by_id(args.old_cache)
    new = _load_by_id(args.out)
    print("\n=== old → new (point_label / question_number / fmt / lvl / subj) ===")
    for iid in args.ids:
        o = (old.get(iid) or {}).get("extract") or {}
        n = (new.get(iid) or {}).get("extract") or {}
        print(
            f"{iid}\n"
            f"  old pt={o.get('point_label')!r} qn={o.get('question_number')!r} "
            f"fmt={o.get('choice_format')!r} lvl={o.get('max_education_level')!r} "
            f"subj={o.get('subject')!r}\n"
            f"  new pt={n.get('point_label')!r} qn={n.get('question_number')!r} "
            f"fmt={n.get('choice_format')!r} lvl={n.get('max_education_level')!r} "
            f"subj={n.get('subject')!r}"
        )


if __name__ == "__main__":
    main()
