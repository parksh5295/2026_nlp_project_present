"""Mild phone-photo / scan normalization (v3).

v2 was too aggressive (JPEG 28–58, ±4° tilt, heavy blur/noise) and made
frozen images unreadable to OCR while professor samples stay ~conf 0.9.
v3 targets sample-like quality: still a bit dirty, but Paddle conf ≥ ~0.8.
"""
from __future__ import annotations

import random
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

# Fraction of images that get the mild phone-like extras (tilt/blur/noise).
AUG_RATE = 0.35


def phone_normalize(
    src: Path | Image.Image,
    dest: Path,
    rng: random.Random,
    *,
    canvas: tuple[int, int] = (640, 880),
) -> Path:
    im = Image.open(src).convert("RGB") if not isinstance(src, Image.Image) else src.convert("RGB")
    # Soft grayscale moment match — keep ink readable.
    g = ImageOps.grayscale(im)
    arr0 = np.asarray(g).astype(np.float32)
    mu, sd = float(arr0.mean()), float(arr0.std()) + 1e-6
    target_mu = rng.uniform(200, 225)
    target_sd = rng.uniform(35, 50)
    arr0 = (arr0 - mu) / sd * target_sd + target_mu
    arr0 = np.clip(arr0, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr0).convert("RGB")

    do_aug = rng.random() < AUG_RATE

    if do_aug:
        angle = rng.uniform(-1.5, 1.5)
        im = im.rotate(angle, expand=True, fillcolor=(245, 245, 245))
        w, h = im.size
        mx = int(w * rng.uniform(0.01, 0.04))
        my = int(h * rng.uniform(0.01, 0.04))
        if mx > 0 and my > 0 and w > 2 * mx and h > 2 * my:
            im = im.crop((mx, my, w - mx, h - my))
        scale = rng.uniform(0.88, 1.05)
        im = im.resize(
            (max(32, int(im.size[0] * scale)), max(32, int(im.size[1] * scale))),
            Image.Resampling.BILINEAR,
        )

    im = ImageOps.contain(im, canvas, method=Image.Resampling.BILINEAR)
    paper = rng.randint(240, 252)
    canvas_im = Image.new("RGB", canvas, (paper, paper, paper))
    x = (canvas[0] - im.size[0]) // 2
    y = (canvas[1] - im.size[1]) // 2
    if do_aug:
        x += rng.randint(-6, 6)
        y += rng.randint(-8, 8)
    canvas_im.paste(im, (max(0, x), max(0, y)))
    im = canvas_im

    if do_aug:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.92, 1.08))
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.92, 1.10))
        if rng.random() < 0.5:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.6)))
        arr = np.asarray(im).astype(np.int16)
        rs = np.random.RandomState(rng.randint(0, 2**31 - 1))
        noise = rs.randint(-8, 9, size=arr.shape, dtype=np.int16)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr)

    dest = dest.with_suffix(".jpg")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Always JPEG 80–95 (readable); slightly lower when aug applied.
    quality = rng.randint(80, 90) if do_aug else rng.randint(90, 95)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    dest.write_bytes(buf.getvalue())
    return dest
