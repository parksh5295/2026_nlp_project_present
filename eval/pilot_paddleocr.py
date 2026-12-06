"""Pilot: PaddleOCR on same frozen standin images as EasyOCR pilot.

Also OCR clean pool PNG twins when present (circled-digit check).

Usage:
  .venv_paddle\\Scripts\\python.exe eval/pilot_paddleocr.py
  .venv_paddle\\Scripts\\python.exe eval/pilot_paddleocr.py --n 10
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.paths import resolve_image  # noqa: E402

CIRCLED = "①②③④⑤"
CHOICE_LIKE = re.compile(
    r"[①②③④⑤]|[1-5]\)|［[1-5]］|\([1-5]\)|⓵|⓶|⓷|⓸|⓹|@"
)


def _circled_set(text: str) -> set[str]:
    return {c for c in CIRCLED if c in (text or "")}


def _pick(stand: list[dict], n: int) -> list[dict]:
    half = max(1, n // 2)
    csat = [r for r in stand if r.get("gold") == "CSAT"]
    non = [r for r in stand if r.get("gold") == "NONCSAT"]
    return csat[:half] + non[: n - half]


def _pool_png_twin(item_id: str) -> Path | None:
    # pool stores clean png for ~half of images
    for rel in (
        f"data/pool_images/csat/{item_id.replace('pool_img_', 'item_')}.png",
        f"data/pool_images/noncsat/{item_id.replace('pool_img_', 'item_')}.png",
    ):
        # ids are like pool_img_csat_0006_q44 → item_csat_0006_q44
        pass
    stem = item_id
    if stem.startswith("pool_img_"):
        stem = "item_" + stem[len("pool_img_") :]
    for folder in ("csat", "noncsat"):
        p = ROOT / "data" / "pool_images" / folder / f"{stem}.png"
        if p.is_file():
            return p
    return None


def _ocr_paddle(ocr, path: Path) -> tuple[str, float]:
    """Return (text, mean_conf). PaddleOCR 2.x result: list of [box, (text, conf)]."""
    result = ocr.ocr(str(path), cls=True)
    lines: list[str] = []
    confs: list[float] = []
    if not result:
        return "", 0.0
    # result may be [ [line, ...], ... ] or None page
    pages = result if isinstance(result, list) else [result]
    for page in pages:
        if not page:
            continue
        for item in page:
            if not item or len(item) < 2:
                continue
            rec = item[1]
            if isinstance(rec, (list, tuple)) and len(rec) >= 2:
                lines.append(str(rec[0]))
                try:
                    confs.append(float(rec[1]))
                except (TypeError, ValueError):
                    pass
            else:
                lines.append(str(rec))
    text = "\n".join(lines)
    mean_c = sum(confs) / len(confs) if confs else 0.0
    return text, mean_c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument(
        "--jsonl",
        type=Path,
        default=ROOT / "data" / "frozen_only_txt.jsonl",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "pilot_paddleocr_10.jsonl",
    )
    args = ap.parse_args()

    from paddleocr import PaddleOCR

    print("loading PaddleOCR (ko)…", flush=True)
    t0 = time.perf_counter()
    # lang=korean; use_angle_cls for tilted phone/scan photos
    ocr = PaddleOCR(use_angle_cls=True, lang="korean", use_gpu=False, show_log=False)
    print(f"reader ready in {time.perf_counter() - t0:.1f}s", flush=True)

    rows = [
        json.loads(l)
        for l in args.jsonl.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    stand = [r for r in rows if r.get("only_txt_role") == "image_ocr_standin"]
    picked = _pick(stand, args.n)

    out_rows: list[dict] = []
    times: list[float] = []

    for i, r in enumerate(picked, 1):
        img = resolve_image(r)
        if img is None:
            print(f"[{i}] SKIP missing {r['id']}", flush=True)
            continue
        base = (r.get("text") or r.get("ocr_text") or "").strip()
        twin = _pool_png_twin(r["id"])

        for kind, path in (("degraded", img), ("clean", twin)):
            if path is None:
                continue
            t1 = time.perf_counter()
            text, mean_c = _ocr_paddle(ocr, path)
            dt = time.perf_counter() - t1
            if kind == "degraded":
                times.append(dt)
            base_c = _circled_set(base)
            easy_c = _circled_set(text)
            row = {
                "id": r["id"],
                "gold": r["gold"],
                "kind": kind,
                "image_path": str(path.relative_to(ROOT).as_posix())
                if path.is_relative_to(ROOT)
                else str(path),
                "sec": round(dt, 2),
                "mean_conf": round(mean_c, 3),
                "base_len": len(base),
                "ocr_len": len(text),
                "base_circled": "".join(sorted(base_c)),
                "ocr_circled": "".join(sorted(easy_c)),
                "base_has_choice_like": bool(CHOICE_LIKE.search(base)),
                "ocr_has_choice_like": bool(CHOICE_LIKE.search(text)),
                "circled_preserved": (base_c <= easy_c) if base_c else None,
                "base_preview": base[:180],
                "ocr_preview": text[:180],
                "ocr_text": text,
            }
            out_rows.append(row)
            print(
                f"[{i}/{len(picked)} {kind}] {r['id']} {r['gold']} "
                f"{dt:.1f}s conf={mean_c:.2f} len {len(base)}→{len(text)} "
                f"circled {''.join(sorted(base_c)) or '-'}→{''.join(sorted(easy_c)) or '-'} "
                f"preserve={row['circled_preserved']}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _summary(kind: str) -> None:
        rs = [r for r in out_rows if r["kind"] == kind]
        if not rs:
            print(f"\n=== {kind}: none ===")
            return
        n = len(rs)
        base_circ = sum(1 for r in rs if r["base_circled"])
        ocr_circ = sum(1 for r in rs if r["ocr_circled"])
        with_base = [r for r in rs if r["base_circled"]]
        preserved = sum(1 for r in with_base if r["circled_preserved"])
        confs = [r["mean_conf"] for r in rs]
        print(f"\n=== paddle {kind} n={n} ===")
        print(
            f"conf: min={min(confs):.2f} median={st.median(confs):.2f} max={max(confs):.2f}"
        )
        print(f"circled present: base {base_circ}/{n} → ocr {ocr_circ}/{n}")
        print(
            f"any choice-like: "
            f"{sum(1 for r in rs if r['base_has_choice_like'])}/{n} → "
            f"{sum(1 for r in rs if r['ocr_has_choice_like'])}/{n}"
        )
        if with_base:
            print(f"circled preserved: {preserved}/{len(with_base)}")
        print("ocr circ by gold:", dict(Counter((r["gold"], bool(r["ocr_circled"])) for r in rs)))

    _summary("degraded")
    _summary("clean")
    if times:
        print(
            f"\ndegraded sec/img: min={min(times):.1f} median={st.median(times):.1f} "
            f"max={max(times):.1f} total={sum(times):.1f}"
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
