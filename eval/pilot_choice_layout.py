"""Validate choice_layout on professor samples (+ optional frozen).

Gold (samples):
  01 → latin4
  02 → circled5 (horizontal)
  03 → none
  04 → circled5 (vertical)

False positive on 03 is a hard fail.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.choice_layout import detect_choice_layout  # noqa: E402

SAMPLES = [
    ("s01", ROOT / "examples/images/question_01_vocabulary.png", "latin4"),
    ("s02", ROOT / "examples/images/question_02_accounting.jpeg", "circled5"),
    ("s03", ROOT / "examples/images/question_03_math.jpg", "none"),
    ("s04", ROOT / "examples/images/question_04_english_reading.jpg", "circled5"),
]


def main() -> None:
    ok = 0
    print(f"{'id':<6} {'gold':<10} {'pred':<10} {'kind':<6} hit  detail")
    for name, path, gold in SAMPLES:
        gray = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY)
        hit = detect_choice_layout(gray)
        good = hit.fmt == gold
        ok += int(good)
        print(
            f"{name:<6} {gold:<10} {hit.fmt:<10} {hit.kind:<6} "
            f"{'OK' if good else 'MISS'}  {hit.detail}"
        )
    print(f"\nsample accuracy: {ok}/{len(SAMPLES)}")
    if ok < len(SAMPLES):
        sys.exit(1)


if __name__ == "__main__":
    main()
