"""Pilot: EasyOCR on N frozen standin images vs existing clip OCR text.

Usage:
  python eval/pilot_easyocr.py            # 5 CSAT + 5 NONCSAT
  python eval/pilot_easyocr.py --n 10
  python eval/pilot_easyocr.py --normalize
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import time
from collections import Counter
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.ocr import image_to_text, make_reader, normalize_choice_marks  # noqa: E402
from csatgate.paths import resolve_image  # noqa: E402

CIRCLED = "①②③④⑤"
CHOICE_LIKE = re.compile(r"[①②③④⑤]|[1-5]\)|［[1-5]］|\([1-5]\)|⓵|⓶|⓷|⓸|⓹")


def _circled_set(text: str) -> set[str]:
    return {c for c in CIRCLED if c in (text or "")}


def _pick(stand: list[dict], n: int) -> list[dict]:
    half = max(1, n // 2)
    csat = [r for r in stand if r.get("gold") == "CSAT"]
    non = [r for r in stand if r.get("gold") == "NONCSAT"]
    return csat[:half] + non[: n - half]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--normalize", action="store_true",
                    help="apply choice-mark normalization (default: off for pilot)")
    ap.add_argument(
        "--jsonl",
        type=Path,
        default=ROOT / "data" / "frozen_only_txt.jsonl",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "pilot_easyocr_10.jsonl",
    )
    args = ap.parse_args()

    rows = [
        json.loads(l)
        for l in args.jsonl.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    stand = [r for r in rows if r.get("only_txt_role") == "image_ocr_standin"]
    picked = _pick(stand, args.n)

    print(f"loading EasyOCR reader (ko+en, cpu)…", flush=True)
    t0 = time.perf_counter()
    reader = make_reader()
    print(f"reader ready in {time.perf_counter() - t0:.1f}s", flush=True)

    out_rows: list[dict] = []
    times: list[float] = []
    for i, r in enumerate(picked, 1):
        img = resolve_image(r)
        if img is None:
            print(f"[{i}/{len(picked)}] SKIP missing image {r['id']}", flush=True)
            continue
        base = (r.get("text") or r.get("ocr_text") or "").strip()
        t1 = time.perf_counter()
        easy = image_to_text(img, reader, normalize=False)
        if args.normalize:
            easy_n = normalize_choice_marks(easy)
        else:
            easy_n = easy
        dt = time.perf_counter() - t1
        times.append(dt)

        base_c = _circled_set(base)
        easy_c = _circled_set(easy_n)
        row = {
            "id": r["id"],
            "gold": r["gold"],
            "image_path": str(img.relative_to(ROOT).as_posix()),
            "sec": round(dt, 2),
            "base_len": len(base),
            "easy_len": len(easy_n),
            "base_circled": "".join(sorted(base_c)),
            "easy_circled": "".join(sorted(easy_c)),
            "base_has_choice_like": bool(CHOICE_LIKE.search(base)),
            "easy_has_choice_like": bool(CHOICE_LIKE.search(easy_n)),
            "circled_preserved": base_c <= easy_c if base_c else None,
            "base_preview": base[:180],
            "easy_preview": easy_n[:180],
            "easy_raw": easy if args.normalize else None,
            "easy_text": easy_n,
        }
        out_rows.append(row)
        print(
            f"[{i}/{len(picked)}] {r['id']} gold={r['gold']} "
            f"{dt:.1f}s len {len(base)}→{len(easy_n)} "
            f"circled {''.join(sorted(base_c)) or '-'}→{''.join(sorted(easy_c)) or '-'} "
            f"preserve={row['circled_preserved']}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n = len(out_rows)
    base_circ = sum(1 for r in out_rows if r["base_circled"])
    easy_circ = sum(1 for r in out_rows if r["easy_circled"])
    base_any = sum(1 for r in out_rows if r["base_has_choice_like"])
    easy_any = sum(1 for r in out_rows if r["easy_has_choice_like"])
    with_base = [r for r in out_rows if r["base_circled"]]
    preserved = sum(1 for r in with_base if r["circled_preserved"])
    by_gold = Counter(
        (r["gold"], bool(r["easy_circled"])) for r in out_rows
    )

    print("\n=== pilot summary ===")
    print(f"n={n} normalize={args.normalize}")
    if times:
        print(
            f"sec/img: min={min(times):.1f} median={st.median(times):.1f} "
            f"max={max(times):.1f} total={sum(times):.1f}"
        )
    print(f"circled present: base {base_circ}/{n} → easy {easy_circ}/{n}")
    print(f"any choice-like: base {base_any}/{n} → easy {easy_any}/{n}")
    if with_base:
        print(
            f"circled set preserved (base⊆easy) among base-circled: "
            f"{preserved}/{len(with_base)}"
        )
    print("easy circ by gold:", dict(by_gold))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
