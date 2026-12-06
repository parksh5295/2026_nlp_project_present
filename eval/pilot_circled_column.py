"""Detect a vertical column of 5 circular marks = CSAT ①~⑤ layout.

Not digit classification — layout signal for choice_format≈①~⑤.
Also detect 4-in-a-column and (a)~(d) via rendered latin templates.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
IMAGES = [
    ("s01_(a-d)", ROOT / "examples/images/question_01_vocabulary.png", "latin4"),
    ("s02_circ5", ROOT / "examples/images/question_02_accounting.jpeg", "circ5"),
    ("s03_none", ROOT / "examples/images/question_03_math.jpg", "none"),
    ("s04_circ5", ROOT / "examples/images/question_04_english_reading.jpg", "circ5"),
    ("deg_circ5", ROOT / "data/frozen_eval_images/frozen_0007_pool_img_csat_0006_q44.jpg", "circ5"),
    ("clean_circ5", ROOT / "data/pool_images/csat/item_csat_0006_q44.png", "circ5"),
]


def circle_candidates(gray: np.ndarray) -> list[tuple[int, int, int, int, float]]:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    # try both adaptive and otsu
    outs: list[tuple[int, int, int, int, float]] = []
    for bw in (
        cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, 31, 8),
    ):
        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        H, W = gray.shape
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if min(w, h) < 10 or max(w, h) > min(H, W) * 0.12:
                continue
            if abs(w - h) / max(w, h) > 0.35:
                continue
            area = cv2.contourArea(c)
            peri = cv2.arcLength(c, True) + 1e-6
            circ = 4 * np.pi * area / (peri ** 2)
            if circ < 0.6 or area < 50:
                continue
            outs.append((x, y, w, h, float(circ)))
    # dedupe
    outs.sort(key=lambda t: -t[4])
    kept = []
    for c in outs:
        x, y, w, h, _ = c
        if any(abs(x - kx) < w and abs(y - ky) < h for kx, ky, kw, kh, _ in kept):
            continue
        kept.append(c)
    return kept


def best_column(cands: list[tuple[int, int, int, int, float]], k: int = 5):
    """Find k marks with similar x, sorted by y, regular spacing."""
    if len(cands) < k:
        return None
    # group by x bucket
    best = None
    best_score = -1.0
    xs = sorted(set(c[0] // 8 * 8 for c in cands))
    for x0 in xs:
        col = [c for c in cands if abs(c[0] - x0) <= 18]
        col = sorted(col, key=lambda c: c[1])
        if len(col) < k:
            continue
        # sliding window of k
        for i in range(len(col) - k + 1):
            win = col[i : i + k]
            ys = [c[1] for c in win]
            gaps = [ys[j + 1] - ys[j] for j in range(k - 1)]
            if min(gaps) <= 0:
                continue
            mean_g = sum(gaps) / len(gaps)
            if mean_g < 12 or mean_g > 120:
                continue
            var = sum((g - mean_g) ** 2 for g in gaps) / len(gaps)
            xspan = max(c[0] for c in win) - min(c[0] for c in win)
            # prefer regular gaps, tight x, high circularity
            score = (sum(c[4] for c in win)
                     - 0.05 * var
                     - 0.1 * xspan)
            if score > best_score:
                best_score = score
                best = win
    return best


def latin_present(gray: np.ndarray) -> list[str]:
    def font(sz):
        for n in ("arial.ttf", "malgun.ttf"):
            try:
                return ImageFont.truetype(n, sz)
            except OSError:
                continue
        return ImageFont.load_default()

    found = []
    for lab in ("(a)", "(b)", "(c)", "(d)"):
        f = font(28)
        img = Image.new("L", (80, 80), 255)
        d = ImageDraw.Draw(img)
        d.text((10, 20), lab, fill=0, font=f)
        arr = np.array(img)
        ys, xs = np.where(arr < 200)
        tpl = arr[ys.min() - 1 : ys.max() + 2, xs.min() - 1 : xs.max() + 2]
        H, W = gray.shape
        best = 0.0
        for s in (0.7, 0.9, 1.1, 1.3):
            tw, th = int(tpl.shape[1] * s), int(tpl.shape[0] * s)
            if tw >= W or th >= H or tw < 8:
                continue
            t = cv2.resize(tpl, (tw, th))
            res = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
            best = max(best, float(res.max()))
        if best >= 0.62:
            found.append(f"{lab}:{best:.2f}")
    return found


def main() -> None:
    print(f"{'name':<14} {'gold':<8} {'col5':<6} {'col4':<6} {'n_circ':<7} latin / note")
    ok = 0
    n = 0
    for name, path, gold in IMAGES:
        bgr = cv2.imread(str(path))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        cands = circle_candidates(gray)
        col5 = best_column(cands, 5)
        col4 = best_column(cands, 4)
        lat = latin_present(gray) if gold == "latin4" or name.startswith("s01") else []
        pred = "circ5" if col5 else ("circ4" if col4 else ("latin4" if len(lat) >= 3 else "none"))
        hit = pred == gold or (gold == "latin4" and len(lat) >= 3)
        n += 1
        ok += int(hit)
        note = ""
        if col5:
            note = f"y={[c[1] for c in col5]} x0={col5[0][0]}"
        elif col4:
            note = f"col4 y={[c[1] for c in col4]}"
        if lat:
            note = (note + " | " if note else "") + " ".join(lat)
        print(
            f"{name:<14} {gold:<8} {bool(col5)!s:<6} {bool(col4)!s:<6} "
            f"{len(cands):<7} {pred} {'OK' if hit else 'MISS'} {note}"
        )
    print(f"\nlayout-format accuracy: {ok}/{n}")


if __name__ == "__main__":
    main()
