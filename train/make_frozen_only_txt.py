"""Build a text-only companion of frozen_eval for pipeline dry-runs.

Keeps every original frozen **text** row as-is, and converts each frozen
**image** row into a text stand-in that reuses the clip OCR already stored
in ``text`` (same id / gold / slot / subject_canon). Image paths are
preserved so vision or a later EasyOCR pass can reactivate the same rows.

  data/frozen_eval.jsonl          # headline set (300; text+image mix varies by version)
  data/frozen_only_txt.jsonl      # this file (300 text; 150/150)

Usage:
    python train/make_frozen_only_txt.py
    python train/make_frozen_only_txt.py --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "frozen_eval.jsonl"
OUT = ROOT / "data" / "frozen_only_txt.jsonl"
VERSION = "v2_from_v13_ocr_standin"
MIN_OCR_CHARS = 40


def _load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _is_image(row: dict) -> bool:
    if (row.get("type") or "").lower() == "image":
        return True
    return bool(row.get("image_path") or row.get("image_path_rel"))


def build(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    n_core = n_standin = 0
    short: list[str] = []

    for r in rows:
        row = dict(r)
        row["frozen_eval_id"] = r["id"]
        row["only_txt_version"] = VERSION

        if _is_image(r):
            text = (r.get("text") or "").strip()
            if len(text) < MIN_OCR_CHARS:
                short.append(r["id"])
            row["only_txt_role"] = "image_ocr_standin"
            row["orig_type"] = "image"
            row["type"] = "text"
            # Keep image_path* so the same row can flip back to vision/OCR.
            row["text"] = text
            n_standin += 1
        else:
            row["only_txt_role"] = "core_text"
            row["orig_type"] = r.get("type") or "text"
            row["type"] = "text"
            n_core += 1

        out.append(row)

    if short:
        raise SystemExit(
            f"OCR stand-in text too short (<{MIN_OCR_CHARS}) for: {short[:10]}"
        )
    if n_core + n_standin != len(rows):
        raise SystemExit("internal count mismatch")
    return out


def verify(rows: list[dict], src: list[dict]) -> None:
    assert len(rows) == len(src) == 300, (len(rows), len(src))
    assert all((r.get("type") or "text") == "text" for r in rows)
    gold = Counter(r["gold"] for r in rows)
    assert gold == {"CSAT": 150, "NONCSAT": 150}, gold
    roles = Counter(r["only_txt_role"] for r in rows)
    n_img = sum(1 for r in src if _is_image(r))
    n_txt = len(src) - n_img
    assert roles == {"core_text": n_txt, "image_ocr_standin": n_img}, roles
    src_ids = [r["id"] for r in src]
    out_ids = [r["id"] for r in rows]
    assert src_ids == out_ids, "id order must match frozen_eval"
    # image paths preserved on stand-ins
    for s, o in zip(src, rows):
        if _is_image(s):
            assert o.get("image_path") or o.get("image_path_rel"), s["id"]
            assert o["only_txt_role"] == "image_ocr_standin"
        else:
            assert o["only_txt_role"] == "core_text"
    slots_src = Counter(r.get("frozen_slot") for r in src)
    slots_out = Counter(r.get("frozen_slot") for r in rows)
    assert slots_src == slots_out
    print("[verify] OK", file=sys.stderr)
    print(
        f"  n={len(rows)} gold={dict(gold)} roles={dict(roles)} "
        f"slots={dict(sorted(slots_out.items()))}",
        file=sys.stderr,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--verify", action="store_true", help="verify existing out only")
    args = ap.parse_args()

    src = _load(args.src)
    if args.verify:
        out = _load(args.out)
        verify(out, src)
        print(f"SHA256 {sha256_file(args.out)}")
        return

    out = build(src)
    verify(out, src)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    digest = sha256_file(args.out)
    print(f"[wrote] {args.out} n={len(out)} SHA256={digest}", file=sys.stderr)
    print(digest)


if __name__ == "__main__":
    main()
