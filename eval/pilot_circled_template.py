"""Pilot: OpenCV template match for ①~⑤ (and optionally (a)~(d)).

Does not use OCR. Multi-scale TM_CCOEFF_NORMED + simple NMS.

Usage:
  python eval/pilot_circled_template.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent

CIRCLED = list("①②③④⑤")
LATIN = ["(a)", "(b)", "(c)", "(d)"]
SAMPLES = [
    ROOT / "examples/images/question_01_vocabulary.png",
    ROOT / "examples/images/question_02_accounting.jpeg",
    ROOT / "examples/images/question_03_math.jpg",
    ROOT / "examples/images/question_04_english_reading.jpg",
    # also one degrade + one clean twin for contrast
    ROOT / "data/frozen_eval_images/frozen_0007_pool_img_csat_0006_q44.jpg",
    ROOT / "data/pool_images/csat/item_csat_0006_q44.png",
]


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("malgun.ttf", "malgunbd.ttf", "gulim.ttc", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_templates(labels: list[str], sizes: tuple[int, ...] = (18, 22, 28, 36, 48)) -> dict[str, list[np.ndarray]]:
    """White glyph on black → better match on inverted binary crops; store grayscale glyph."""
    out: dict[str, list[np.ndarray]] = {lab: [] for lab in labels}
    for size in sizes:
        font = _font(size)
        for lab in labels:
            # pad so circle edge is inside template
            img = Image.new("L", (size * 2, size * 2), 255)
            draw = ImageDraw.Draw(img)
            # measure
            bbox = draw.textbbox((0, 0), lab, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            x = (img.width - tw) // 2 - bbox[0]
            y = (img.height - th) // 2 - bbox[1]
            draw.text((x, y), lab, fill=0, font=font)
            # tight crop with 2px pad
            arr = np.array(img)
            ys, xs = np.where(arr < 200)
            if len(xs) == 0:
                continue
            y0, y1 = max(0, ys.min() - 2), min(arr.shape[0], ys.max() + 3)
            x0, x1 = max(0, xs.min() - 2), min(arr.shape[1], xs.max() + 3)
            crop = arr[y0:y1, x0:x1]
            out[lab].append(crop)
    return out


def _nms(hits: list[tuple[int, int, int, int, float]], iou_thr: float = 0.3) -> list[tuple[int, int, int, int, float]]:
    if not hits:
        return []
    hits = sorted(hits, key=lambda h: -h[4])
    kept: list[tuple[int, int, int, int, float]] = []

    def iou(a, b) -> float:
        ax0, ay0, aw, ah, _ = a
        bx0, by0, bw, bh, _ = b
        ax1, ay1 = ax0 + aw, ay0 + ah
        bx1, by1 = bx0 + bw, by0 + bh
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
        iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        union = aw * ah + bw * bh - inter
        return inter / union if union else 0.0

    for h in hits:
        if all(iou(h, k) < iou_thr for k in kept):
            kept.append(h)
    return kept


def match_labels(
    gray: np.ndarray,
    templates: dict[str, list[np.ndarray]],
    *,
    thr: float = 0.72,
    scales: tuple[float, ...] = (0.7, 0.85, 1.0, 1.15, 1.35, 1.6),
) -> dict[str, list[tuple[int, int, int, int, float]]]:
    found: dict[str, list[tuple[int, int, int, int, float]]] = {k: [] for k in templates}
    H, W = gray.shape[:2]
    for lab, tpls in templates.items():
        hits: list[tuple[int, int, int, int, float]] = []
        for tpl0 in tpls:
            th0, tw0 = tpl0.shape[:2]
            for s in scales:
                tw, th = max(8, int(tw0 * s)), max(8, int(th0 * s))
                if tw >= W or th >= H:
                    continue
                tpl = cv2.resize(tpl0, (tw, th), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
                loc = np.where(res >= thr)
                for y, x in zip(loc[0].tolist(), loc[1].tolist()):
                    hits.append((x, y, tw, th, float(res[y, x])))
        found[lab] = _nms(hits)[:8]  # keep top few
    return found


def summarize(path: Path, circled_tmpls, latin_tmpls) -> None:
    bgr = cv2.imread(str(path))
    if bgr is None:
        print(f"MISSING {path}")
        return
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # slight denoise helps JPEG
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    circ = match_labels(gray, circled_tmpls, thr=0.70)
    present = [lab for lab, hs in circ.items() if hs]
    best = {lab: (max(h[4] for h in hs) if hs else 0.0) for lab, hs in circ.items()}
    print("=" * 60)
    print(f"{path.relative_to(ROOT).as_posix()}  {gray.shape[1]}x{gray.shape[0]}")
    print(
        f"  circled present: {''.join(present) or '-'}  "
        f"scores="
        + ",".join(f"{lab}={best[lab]:.2f}" for lab in CIRCLED)
    )
    for lab in present:
        for x, y, w, h, s in circ[lab][:3]:
            print(f"    {lab} @({x},{y}) {w}x{h} score={s:.3f}")

    # latin only for sample 01-ish
    if "question_01" in path.name or "(a)" in path.name:
        lat = match_labels(gray, latin_tmpls, thr=0.65)
        present_l = [lab for lab, hs in lat.items() if hs]
        print(f"  latin present: {present_l or '-'}  "
              + ",".join(f"{lab}={max((h[4] for h in lat[lab]), default=0):.2f}" for lab in LATIN))


def main() -> None:
    print("rendering templates…", flush=True)
    circled_tmpls = render_templates(CIRCLED)
    latin_tmpls = render_templates(LATIN, sizes=(16, 20, 24, 32))
    for lab, ts in circled_tmpls.items():
        print(f"  {lab}: {len(ts)} scales", flush=True)

    paths = list(SAMPLES)
    if len(sys.argv) > 1:
        paths = [Path(p) for p in sys.argv[1:]]
    for p in paths:
        summarize(p, circled_tmpls, latin_tmpls)


if __name__ == "__main__":
    main()
