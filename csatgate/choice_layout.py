"""Geometric choice-mark layout detector (no OCR).

Detects:
  - vertical column of 4–5 circular marks  → ``circled4`` / ``circled5``
  - horizontal row of 4–5 evenly spaced circles (bottom band) → same
  - rendered ``(a)~(d)`` template hits → ``latin4``

False positives on short-answer pages are worse than misses — keep
thresholds strict; require equal spacing for rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

Format = Literal["circled5", "circled4", "latin4", "none"]


@dataclass
class LayoutHit:
    fmt: Format
    kind: str  # "col" | "row" | "latin"
    n: int
    detail: str = ""


def _circle_contours(gray: np.ndarray) -> list[tuple[float, float, float]]:
    """Return (cx, cy, radius) from near-circular contours."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    outs: list[tuple[float, float, float]] = []
    for bw in (
        cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8
        ),
    ):
        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        H, W = gray.shape
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if min(w, h) < 8 or max(w, h) > min(H, W) * 0.10:
                continue
            if abs(w - h) / max(w, h) > 0.35:
                continue
            area = cv2.contourArea(c)
            peri = cv2.arcLength(c, True) + 1e-6
            circ = 4 * np.pi * area / (peri ** 2)
            if circ < 0.62 or area < 40:
                continue
            outs.append((x + w / 2.0, y + h / 2.0, max(w, h) / 2.0))
    # dedupe by center
    outs.sort(key=lambda t: -t[2])
    kept: list[tuple[float, float, float]] = []
    for cx, cy, r in outs:
        if any((cx - kx) ** 2 + (cy - ky) ** 2 < (max(r, kr) * 1.2) ** 2 for kx, ky, kr in kept):
            continue
        kept.append((cx, cy, r))
    return kept


def _hough_circles(gray: np.ndarray) -> list[tuple[float, float, float]]:
    H, W = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    out: list[tuple[float, float, float]] = []
    for min_r, max_r, p2 in (
        (5, 16, 22),
        (6, 20, 18),
        (4, 14, 28),
    ):
        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(12, W // 40),
            param1=60,
            param2=p2,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is None:
            continue
        for x, y, r in circles[0]:
            out.append((float(x), float(y), float(r)))
    # dedupe
    out.sort(key=lambda t: -t[2])
    kept: list[tuple[float, float, float]] = []
    for cx, cy, r in out:
        if any((cx - kx) ** 2 + (cy - ky) ** 2 < (max(r, kr) * 1.5) ** 2 for kx, ky, kr in kept):
            continue
        kept.append((cx, cy, r))
    return kept


def _even_gaps(vals: list[float], *, rel_std_max: float = 0.25) -> bool:
    if len(vals) < 2:
        return False
    gaps = np.diff(sorted(vals))
    if gaps.min() <= 0:
        return False
    mean = float(gaps.mean())
    if mean < 15:
        return False
    return float(gaps.std()) / (mean + 1e-9) < rel_std_max


def find_choice_column(
    pts: list[tuple[float, float, float]],
    *,
    k: int = 5,
    x_tol: float = 22.0,
) -> list[tuple[float, float, float]] | None:
    """Vertical stack: similar x, k marks, even y-gaps."""
    if len(pts) < k:
        return None
    best = None
    best_score = -1.0
    xs = sorted({int(p[0] // 10) * 10 for p in pts})
    for x0 in xs:
        col = sorted([p for p in pts if abs(p[0] - x0) <= x_tol], key=lambda p: p[1])
        if len(col) < k:
            continue
        for i in range(len(col) - k + 1):
            win = col[i : i + k]
            ys = [p[1] for p in win]
            if not _even_gaps(ys, rel_std_max=0.30):
                continue
            gaps = np.diff(ys)
            mean_g = float(gaps.mean())
            if mean_g < 14 or mean_g > 140:
                continue
            xspan = max(p[0] for p in win) - min(p[0] for p in win)
            score = -0.1 * xspan - float(gaps.std())
            if score > best_score:
                best_score = score
                best = win
    return best


def find_choice_row(
    pts: list[tuple[float, float, float]],
    *,
    k: int = 5,
    y_min_frac: float = 0.55,
    img_h: int,
    img_w: int,
    y_tol: float = 18.0,
) -> list[tuple[float, float, float]] | None:
    """Horizontal row in lower band: similar y, k marks, even x-gaps.

    Noisy extra blobs break contiguous windows — search subsets when n is small,
    and require the row to span a large fraction of page width (rejects letter
    holes / watermark crumbs).
    """
    from itertools import combinations

    band = [p for p in pts if p[1] >= img_h * y_min_frac]
    if len(band) < k:
        return None
    best = None
    best_score = -1.0
    ys = sorted({int(p[1] // 8) * 8 for p in band})
    min_span = 0.40 * img_w
    for y0 in ys:
        row = [p for p in band if abs(p[1] - y0) <= y_tol]
        if len(row) < k:
            continue
        # similar radius within the candidate set (choice marks ≈ same size)
        radii = np.array([p[2] for p in row], dtype=np.float64)
        med_r = float(np.median(radii))
        row = [p for p in row if abs(p[2] - med_r) <= max(3.0, 0.45 * med_r)]
        if len(row) < k:
            continue
        row = sorted(row, key=lambda p: p[0])

        def _consider(win: list[tuple[float, float, float]]) -> None:
            nonlocal best, best_score
            xs = [p[0] for p in win]
            if not _even_gaps(xs, rel_std_max=0.22):
                return
            gaps = np.diff(xs)
            mean_g = float(gaps.mean())
            span = xs[-1] - xs[0]
            if mean_g < 28 or mean_g > 200:
                return
            if span < min_span:
                return
            yspan = max(p[1] for p in win) - min(p[1] for p in win)
            if yspan > 20:
                return
            score = (
                (win[0][1] / img_h) * 2.0
                + span / img_w
                - float(gaps.std()) / (mean_g + 1e-9)
                - yspan / 10.0
            )
            if score > best_score:
                best_score = score
                best = win

        # contiguous windows
        for i in range(len(row) - k + 1):
            _consider(row[i : i + k])
        # subset search when a few distractors sit on the same line
        if len(row) <= 12:
            for comb in combinations(range(len(row)), k):
                _consider([row[i] for i in comb])
    return best


def _latin_scores(gray: np.ndarray) -> dict[str, float]:
    def font(sz: int):
        for n in ("arial.ttf", "malgun.ttf"):
            try:
                return ImageFont.truetype(n, sz)
            except OSError:
                continue
        return ImageFont.load_default()

    scores: dict[str, float] = {}
    H, W = gray.shape
    for lab in ("(a)", "(b)", "(c)", "(d)"):
        f = font(28)
        img = Image.new("L", (80, 80), 255)
        d = ImageDraw.Draw(img)
        d.text((10, 20), lab, fill=0, font=f)
        arr = np.array(img)
        ys, xs = np.where(arr < 200)
        if len(xs) == 0:
            scores[lab] = 0.0
            continue
        tpl = arr[ys.min() - 1 : ys.max() + 2, xs.min() - 1 : xs.max() + 2]
        best = 0.0
        for s in (0.7, 0.9, 1.1, 1.3):
            tw, th = int(tpl.shape[1] * s), int(tpl.shape[0] * s)
            if tw >= W or th >= H or tw < 8:
                continue
            t = cv2.resize(tpl, (tw, th))
            res = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
            best = max(best, float(res.max()))
        scores[lab] = best
    return scores


def detect_choice_layout(gray: np.ndarray) -> LayoutHit:
    """Return best layout guess. Prefer none over false circled hits."""
    H, W = gray.shape
    pts = _circle_contours(gray) + _hough_circles(gray)
    # merge contour+hough
    merged: list[tuple[float, float, float]] = []
    for cx, cy, r in sorted(pts, key=lambda t: -t[2]):
        if any((cx - kx) ** 2 + (cy - ky) ** 2 < (max(r, kr) * 1.3) ** 2 for kx, ky, kr in merged):
            continue
        merged.append((cx, cy, r))

    lat = _latin_scores(gray)
    lat_hits = [lab for lab, s in lat.items() if s >= 0.62]
    # Prefer latin when clear — letter counters / ink blobs fake short columns.
    if len(lat_hits) >= 3:
        return LayoutHit(
            "latin4",
            "latin",
            len(lat_hits),
            ",".join(f"{k}:{lat[k]:.2f}" for k in lat_hits),
        )

    col5 = find_choice_column(merged, k=5)
    if col5:
        return LayoutHit("circled5", "col", 5, f"y={[int(p[1]) for p in col5]}")
    row5 = find_choice_row(merged, k=5, img_h=H, img_w=W, y_min_frac=0.55)
    if row5:
        return LayoutHit(
            "circled5",
            "row",
            5,
            f"x={[int(p[0]) for p in row5]} y={int(np.mean([p[1] for p in row5]))}",
        )

    # circled4 is easy to fake — only left-margin columns or wide bottom rows.
    col4 = find_choice_column(merged, k=4)
    if col4 and (sum(p[0] for p in col4) / 4) < 0.28 * W:
        return LayoutHit("circled4", "col", 4, f"y={[int(p[1]) for p in col4]}")
    row4 = find_choice_row(merged, k=4, img_h=H, img_w=W, y_min_frac=0.70)
    if row4:
        return LayoutHit(
            "circled4",
            "row",
            4,
            f"x={[int(p[0]) for p in row4]} y={int(np.mean([p[1] for p in row4]))}",
        )

    return LayoutHit("none", "none", 0, f"n_pts={len(merged)}")


def detect_choice_format(path: str) -> Format:
    bgr = cv2.imread(path)
    if bgr is None:
        return "none"
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return detect_choice_layout(gray).fmt
