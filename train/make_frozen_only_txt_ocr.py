"""Build OCR standin companion of frozen_eval (keeps PDF standin intact).

  data/frozen_eval.jsonl           # images (phone_normalize_v3)
  data/frozen_only_txt.jsonl       # v2 PDF-clip standin — DO NOT overwrite
  data/frozen_only_txt_ocr.jsonl   # v3 Paddle OCR standin — this file

Same 300 ids / slots / gold. Only ``image_ocr_standin`` ``text`` changes
(via ``csatgate.ocr.image_to_text``).

Usage:
    .venv_paddle\\Scripts\\python.exe train/make_frozen_only_txt_ocr.py
    .venv_paddle\\Scripts\\python.exe train/make_frozen_only_txt_ocr.py --limit 10
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.ocr import image_to_text, make_reader  # noqa: E402
from csatgate.paths import resolve_image  # noqa: E402

SRC = ROOT / "data" / "frozen_eval.jsonl"
OUT = ROOT / "data" / "frozen_only_txt_ocr.jsonl"
VERSION = "v3_paddle_ocr_standin"
MIN_CHARS = 20  # OCR can be short; don't fail the whole set


def _load(path: Path) -> list[dict]:
    return [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def _is_image(row: dict) -> bool:
    if (row.get("type") or "").lower() == "image":
        return True
    return bool(row.get("image_path") or row.get("image_path_rel"))


def build(rows: list[dict], *, limit: int = 0) -> list[dict]:
    reader = make_reader()
    out: list[dict] = []
    n_core = n_standin = 0
    times: list[float] = []

    for i, r in enumerate(rows):
        row = dict(r)
        row["frozen_eval_id"] = r["id"]
        row["only_txt_version"] = VERSION

        if _is_image(r):
            if limit and n_standin >= limit:
                # still emit remaining image rows with empty placeholder? no —
                # for --limit dry-run, stop after rewriting N standins and copy rest as PDF text
                text = (r.get("text") or r.get("ocr_text") or "").strip()
                row["only_txt_role"] = "image_ocr_standin"
                row["orig_type"] = "image"
                row["type"] = "text"
                row["text"] = text
                row["standin_kind"] = "pdf_clip_passthrough"
                out.append(row)
                n_standin += 1
                continue

            img = resolve_image(r)
            if img is None:
                raise SystemExit(f"missing image for {r['id']}")
            t0 = time.perf_counter()
            text = image_to_text(img, reader, normalize=True).strip()
            dt = time.perf_counter() - t0
            times.append(dt)
            row["only_txt_role"] = "image_ocr_standin"
            row["orig_type"] = "image"
            row["type"] = "text"
            row["pdf_clip_text"] = (r.get("text") or r.get("ocr_text") or "")
            row["text"] = text
            row["ocr_text"] = text
            row["standin_kind"] = "paddle_ocr"
            row["ocr_sec"] = round(dt, 2)
            n_standin += 1
            print(
                f"[{n_standin}] {r['id']} {dt:.1f}s len={len(text)}",
                flush=True,
            )
        else:
            row["only_txt_role"] = "core_text"
            row["orig_type"] = r.get("type") or "text"
            row["type"] = "text"
            n_core += 1
        out.append(row)

    if times:
        print(
            f"OCR n={len(times)} total={sum(times):.0f}s "
            f"median={sorted(times)[len(times)//2]:.1f}s",
            flush=True,
        )
    print(f"core={n_core} standin={n_standin}", flush=True)
    return out


def verify(rows: list[dict], src: list[dict]) -> None:
    assert len(rows) == len(src) == 300, (len(rows), len(src))
    gold = Counter(r["gold"] for r in rows)
    assert gold == {"CSAT": 150, "NONCSAT": 150}, gold
    roles = Counter(r.get("only_txt_role") for r in rows)
    n_img = sum(1 for r in src if _is_image(r))
    assert roles["image_ocr_standin"] == n_img, roles
    assert [r["id"] for r in rows] == [r["id"] for r in src]
    short = [
        r["id"]
        for r in rows
        if r.get("only_txt_role") == "image_ocr_standin"
        and r.get("standin_kind") == "paddle_ocr"
        and len(r.get("text") or "") < MIN_CHARS
    ]
    print("[verify]", dict(roles), f"ocr_short(<{MIN_CHARS})={len(short)}", file=sys.stderr)
    if short:
        print("  short ids:", short[:12], file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=0, help="OCR only first N standins (debug)")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    src = _load(args.src)
    if args.verify_only:
        rows = _load(args.out)
        verify(rows, src)
        return

    rows = build(src, limit=args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    h = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"wrote {args.out} sha256={h}")
    if not args.limit:
        verify(rows, src)


if __name__ == "__main__":
    main()
