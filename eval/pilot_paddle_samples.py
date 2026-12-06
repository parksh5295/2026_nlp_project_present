"""PaddleOCR on professor-provided sample images (live-quality proxy)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = [
    ROOT / "examples/images/question_01_vocabulary.png",
    ROOT / "examples/images/question_02_accounting.jpeg",
    ROOT / "examples/images/question_03_math.jpg",
    ROOT / "examples/images/question_04_english_reading.jpg",
]
CIRCLED = "①②③④⑤"


def main() -> None:
    from paddleocr import PaddleOCR

    print("loading PaddleOCR…", flush=True)
    ocr = PaddleOCR(use_angle_cls=True, lang="korean", use_gpu=False, show_log=False)
    for path in SAMPLES:
        if not path.is_file():
            print(f"MISSING {path}")
            continue
        t0 = time.perf_counter()
        result = ocr.ocr(str(path), cls=True)
        dt = time.perf_counter() - t0
        lines: list[str] = []
        confs: list[float] = []
        for page in result or []:
            if not page:
                continue
            for item in page:
                if not item or len(item) < 2:
                    continue
                rec = item[1]
                if isinstance(rec, (list, tuple)) and len(rec) >= 2:
                    lines.append(str(rec[0]))
                    confs.append(float(rec[1]))
        text = "\n".join(lines)
        circ = "".join(c for c in CIRCLED if c in text)
        digits = sorted({c for c in text if c in "12345"})
        mean_c = sum(confs) / len(confs) if confs else 0.0
        print("=" * 60, flush=True)
        print(
            f"{path.name} {dt:.1f}s n_lines={len(lines)} "
            f"conf={mean_c:.2f} len={len(text)} "
            f"circled={circ or '-'} digits={''.join(digits) or '-'}",
            flush=True,
        )
        preview = text[:500].replace("\n", " / ")
        print(preview, flush=True)


if __name__ == "__main__":
    main()
