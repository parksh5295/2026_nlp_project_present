"""PaddleOCR conf check on 10 frozen images after phone_aug v3 renorm."""
from __future__ import annotations

import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from csatgate.paths import resolve_image  # noqa: E402

CIRCLED = "①②③④⑤"


def main() -> None:
    from paddleocr import PaddleOCR

    rows = [
        json.loads(l)
        for l in (ROOT / "data" / "frozen_only_txt.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if l.strip()
    ]
    stand = [r for r in rows if r.get("only_txt_role") == "image_ocr_standin"]
    csat = [r for r in stand if r.get("gold") == "CSAT"][:5]
    non = [r for r in stand if r.get("gold") == "NONCSAT"][:5]
    picked = csat + non

    print("loading PaddleOCR…", flush=True)
    ocr = PaddleOCR(use_angle_cls=True, lang="korean", use_gpu=False, show_log=False)
    confs = []
    lens = []
    circ_n = 0
    for i, r in enumerate(picked, 1):
        img = resolve_image(r)
        t0 = time.perf_counter()
        result = ocr.ocr(str(img), cls=True)
        dt = time.perf_counter() - t0
        lines, cs = [], []
        for page in result or []:
            if not page:
                continue
            for item in page:
                if item and len(item) >= 2 and isinstance(item[1], (list, tuple)):
                    lines.append(str(item[1][0]))
                    cs.append(float(item[1][1]))
        text = "\n".join(lines)
        mean_c = sum(cs) / len(cs) if cs else 0.0
        confs.append(mean_c)
        lens.append(len(text))
        has_c = any(c in text for c in CIRCLED)
        circ_n += int(has_c)
        print(
            f"[{i}/10] {r['id']} {r['gold']} {dt:.1f}s "
            f"conf={mean_c:.2f} len={len(text)} circ={has_c} "
            f"aug={r.get('image_aug')}",
            flush=True,
        )
        print(" ", text[:120].replace("\n", " / "), flush=True)

    print("\n=== summary (phone_normalize_v3) ===")
    print(
        f"conf: min={min(confs):.2f} median={st.median(confs):.2f} "
        f"max={max(confs):.2f}  mean={st.mean(confs):.2f}"
    )
    print(f"len:  min={min(lens)} median={st.median(lens)} max={max(lens)}")
    print(f"circled unicode: {circ_n}/10")
    print(f"conf>=0.80: {sum(1 for c in confs if c >= 0.80)}/10")
    print(f"conf>=0.70: {sum(1 for c in confs if c >= 0.70)}/10")


if __name__ == "__main__":
    main()
