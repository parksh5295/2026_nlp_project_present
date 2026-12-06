"""Template match v2: bootstrap real glyphs from sample_04, then score all images.

Also reports (a)~(d) on sample_01 with rendered templates.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
CIRCLED = list("①②③④⑤")
LATIN = ["(a)", "(b)", "(c)", "(d)"]

IMAGES = {
    "s01": ROOT / "examples/images/question_01_vocabulary.png",
    "s02": ROOT / "examples/images/question_02_accounting.jpeg",
    "s03": ROOT / "examples/images/question_03_math.jpg",
    "s04": ROOT / "examples/images/question_04_english_reading.jpg",
    "deg": ROOT / "data/frozen_eval_images/frozen_0007_pool_img_csat_0006_q44.jpg",
    "clean": ROOT / "data/pool_images/csat/item_csat_0006_q44.png",
}


def _font(size: int):
    for name in ("malgun.ttf", "gulim.ttc", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_one(lab: str, size: int = 36) -> np.ndarray:
    font = _font(size)
    img = Image.new("L", (size * 3, size * 3), 255)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), lab, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (img.width - tw) // 2 - bbox[0]
    y = (img.height - th) // 2 - bbox[1]
    draw.text((x, y), lab, fill=0, font=font)
    arr = np.array(img)
    ys, xs = np.where(arr < 200)
    y0, y1 = max(0, ys.min() - 2), min(arr.shape[0], ys.max() + 3)
    x0, x1 = max(0, xs.min() - 2), min(arr.shape[1], xs.max() + 3)
    return arr[y0:y1, x0:x1]


def nms(hits, iou_thr=0.35):
    hits = sorted(hits, key=lambda h: -h[4])
    kept = []

    def iou(a, b):
        ax0, ay0, aw, ah, _ = a
        bx0, by0, bw, bh, _ = b
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        union = aw * ah + bw * bh - inter
        return inter / union if union else 0.0

    for h in hits:
        if all(iou(h, k) < iou_thr for k in kept):
            kept.append(h)
    return kept


def match(gray, tpl, thr=0.62, scales=(0.6, 0.75, 0.9, 1.0, 1.2, 1.45, 1.7)):
    H, W = gray.shape
    th0, tw0 = tpl.shape
    hits = []
    for s in scales:
        tw, th = max(10, int(tw0 * s)), max(10, int(th0 * s))
        if tw >= W or th >= H:
            continue
        t = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= thr)
        for y, x in zip(ys.tolist(), xs.tolist()):
            hits.append((x, y, tw, th, float(res[y, x])))
    return nms(hits)


def bootstrap_from_s04(gray_s04: np.ndarray) -> dict[str, np.ndarray]:
    """Find five vertically stacked marks in lower-left choice column of s04."""
    H, W = gray_s04.shape
    # choice column roughly left, bottom 35%
    roi = gray_s04[int(H * 0.55) :, : int(W * 0.25)]
    # binary
    blur = cv2.GaussianBlur(roi, (3, 3), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < 8 or h < 8 or w > 60 or h > 60:
            continue
        aspect = w / h
        if aspect < 0.6 or aspect > 1.4:
            continue
        area = cv2.contourArea(c)
        if area < 40:
            continue
        circ = 4 * np.pi * area / (cv2.arcLength(c, True) ** 2 + 1e-6)
        if circ < 0.55:
            continue
        cands.append((y, x, w, h))
    cands.sort()  # top to bottom
    # take up to 5 most circular-ish by vertical spacing
    print(f"  s04 contour circle-cands in ROI: {len(cands)}")
    picked = cands[:5] if len(cands) >= 5 else cands
    out = {}
    for i, (y, x, w, h) in enumerate(picked):
        # map ROI coords → full image, pad
        gy, gx = y + int(H * 0.55), x
        pad = 2
        crop = gray_s04[
            max(0, gy - pad) : min(H, gy + h + pad),
            max(0, gx - pad) : min(W, gx + w + pad),
        ]
        lab = CIRCLED[i] if i < 5 else f"?{i}"
        out[lab] = crop
        print(f"  bootstrap {lab} from s04 @({gx},{gy}) {crop.shape[1]}x{crop.shape[0]}")
    return out


def score_image(name: str, path: Path, templates: dict[str, np.ndarray], thr: float) -> set[str]:
    bgr = cv2.imread(str(path))
    if bgr is None:
        print(f"{name}: MISSING")
        return set()
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    present = set()
    print(f"\n=== {name} {path.name} {gray.shape[1]}x{gray.shape[0]} thr={thr} ===")
    # per-label: best score; avoid same location stealing multiple labels via global NMS later
    all_hits = []  # (lab, x,y,w,h,s)
    for lab, tpl in templates.items():
        for h in match(gray, tpl, thr=thr):
            all_hits.append((lab, *h))
    # greedy assign: highest score first, suppress nearby
    all_hits.sort(key=lambda t: -t[5])
    taken = []
    assigned = {}
    for lab, x, y, w, h, s in all_hits:
        box = (x, y, w, h, s)
        conflict = False
        for tx, ty, tw, th, _ in taken:
            ix0, iy0 = max(x, tx), max(y, ty)
            ix1, iy1 = min(x + w, tx + tw), min(y + h, ty + th)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            if inter > 0.3 * min(w * h, tw * th):
                conflict = True
                break
        if conflict:
            continue
        if lab in assigned:
            continue
        assigned[lab] = (x, y, w, h, s)
        taken.append(box)
        present.add(lab)
    print(f"  present: {''.join(sorted(present, key=lambda c: CIRCLED.index(c) if c in CIRCLED else 9)) or '-'}")
    for lab in CIRCLED:
        if lab in assigned:
            x, y, w, h, s = assigned[lab]
            print(f"    {lab} @({x},{y}) score={s:.3f}")
    return present


def main() -> None:
    s04 = cv2.imread(str(IMAGES["s04"]), cv2.IMREAD_GRAYSCALE)
    s04 = cv2.GaussianBlur(s04, (3, 3), 0)
    print("bootstrap templates from sample_04 contours…")
    boot = bootstrap_from_s04(s04)
    if len(boot) < 3:
        print("bootstrap weak — falling back to rendered Malgun glyphs")
        boot = {lab: render_one(lab, 36) for lab in CIRCLED}

    # also try rendered-only for comparison on s04
    rendered = {lab: render_one(lab, 32) for lab in CIRCLED}

    print("\n--- with BOOTSTRAPPED templates ---")
    results = {}
    for name, path in IMAGES.items():
        results[name] = score_image(name, path, boot, thr=0.58)

    print("\n--- with RENDERED templates on s02/s04 (compare) ---")
    for name in ("s02", "s04", "clean"):
        score_image(name + "_rend", IMAGES[name], rendered, thr=0.58)

    # latin on s01
    print("\n--- latin (a)~(d) on s01 (rendered) ---")
    gray = cv2.GaussianBlur(
        cv2.cvtColor(cv2.imread(str(IMAGES["s01"])), cv2.COLOR_BGR2GRAY), (3, 3), 0
    )
    for lab in LATIN:
        hits = match(gray, render_one(lab, 28), thr=0.60)
        best = max((h[4] for h in hits), default=0.0)
        print(f"  {lab}: n={len(hits)} best={best:.3f}")

    print("\n=== SUMMARY (bootstrapped) ===")
    for name, present in results.items():
        gold = {
            "s01": set(),  # (a)-(d) not circled
            "s02": set(CIRCLED),
            "s03": set(),
            "s04": set(CIRCLED),
            "deg": set(CIRCLED),
            "clean": set(CIRCLED),
        }[name]
        if not gold:
            print(f"  {name}: found={''.join(sorted(present)) or '-'} (no circled gold)")
        else:
            recall = len(present & gold) / len(gold)
            print(
                f"  {name}: found={''.join(c for c in CIRCLED if c in present) or '-'} "
                f"recall={recall:.0%} missing={''.join(c for c in CIRCLED if c not in present) or '-'}"
            )


if __name__ == "__main__":
    main()
