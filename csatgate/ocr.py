"""Local image→text via PaddleOCR.

Standin rebuild (``frozen_only_txt_ocr.jsonl``) and ``StudentSystem`` image
respond must call the same ``image_to_text`` so train/serve stay identical.

Install once from ``requirements.txt`` (single env):
  pip install -r requirements.txt

Choice marks ①~⑤ are usually lost by OCR; use ``csatgate.choice_layout``
for ``choice_format`` / count signals on images.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# Common OCR misreads of circled digits (rarely emitted; cheap to keep).
_CHOICE_NORM = str.maketrans({
    "⓵": "①", "⓶": "②", "⓷": "③", "⓸": "④", "⓹": "⑤",
    "❶": "①", "❷": "②", "❸": "③", "❹": "④", "❺": "⑤",
    "➀": "①", "➁": "②", "➂": "③", "➃": "④", "➄": "⑤",
    "㊀": "①", "㊁": "②", "㊂": "③", "㊃": "④", "㊄": "⑤",
})
_PAREN_DIGIT = re.compile(r"(?<!\w)\(([1-5])\)(?!\w)")
_FULLWIDTH_PAREN = re.compile(r"（([１-５1-5])）")
_FW_DIGITS = str.maketrans("１２３４５", "12345")


def normalize_choice_marks(text: str) -> str:
    if not text:
        return text
    t = text.translate(_CHOICE_NORM)
    t = _PAREN_DIGIT.sub(lambda m: "①②③④⑤"[int(m.group(1)) - 1], t)

    def _fw(m: re.Match[str]) -> str:
        d = m.group(1).translate(_FW_DIGITS)
        return "①②③④⑤"[int(d) - 1]

    return _FULLWIDTH_PAREN.sub(_fw, t)


def make_reader(**_kwargs: Any) -> Any:
    """Build a PaddleOCR reader (CPU, Korean)."""
    from paddleocr import PaddleOCR

    # show_log=False keeps standin rebuilds quiet
    return PaddleOCR(use_angle_cls=True, lang="korean", use_gpu=False, show_log=False)


def image_to_text(
    path: str | Path,
    reader: Any | None = None,
    *,
    normalize: bool = True,
) -> str:
    """OCR one image. Shared by standin rebuild and live image respond()."""
    if reader is None:
        reader = make_reader()
    result = reader.ocr(str(path), cls=True)
    lines: list[str] = []
    for page in result or []:
        if not page:
            continue
        for item in page:
            if not item or len(item) < 2:
                continue
            rec = item[1]
            if isinstance(rec, (list, tuple)) and len(rec) >= 1:
                lines.append(str(rec[0]))
            else:
                lines.append(str(rec))
    text = "\n".join(lines)
    return normalize_choice_marks(text) if normalize else text


def try_make_reader() -> Any | None:
    """Soft-load for StudentSystem.__init__ — never raise out."""
    try:
        return make_reader()
    except Exception as exc:
        print(f"[ocr] reader init failed: {exc}", file=sys.stderr)
        return None
