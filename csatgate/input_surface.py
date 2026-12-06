"""Surface text for rules / kNN / gates — aligned with live serve inputs.

Production inputs are either plain text **or** an image (vision extract).
Dataset rows often keep a PDF-clip / OCR string on ``type=image`` items for
debugging; that must **not** leak into stacker features or gates, or eval
scores the “image + free PDF text” cheat path.
"""
from __future__ import annotations

from typing import Any, Mapping

from .textnorm import normalize_input


def is_image_item(row: Mapping[str, Any] | None) -> bool:
    if not row:
        return False
    if (row.get("type") or "").lower() == "image":
        return True
    if row.get("standin_kind") == "factchat_vision":
        return True
    # Live respond: image_path set and caller intends vision (no usable text).
    if row.get("image_path") or row.get("image_path_rel"):
        if (row.get("type") or "text").lower() != "text":
            return True
    return False


def surface_text_for_item(
    row: Mapping[str, Any] | None,
    *,
    strip_image_pdf_text: bool = True,
) -> str:
    """Return text used for local features/gates/knn/encoder.

    If ``strip_image_pdf_text`` and the row is an image item, return empty
    string so only the FactChat **vision extract** (plus optional layout
    cues) informs the decision — matching hidden-test image serving.
    """
    if row is None:
        return ""
    if strip_image_pdf_text and is_image_item(row):
        return ""
    return normalize_input(str(row.get("text") or ""))
