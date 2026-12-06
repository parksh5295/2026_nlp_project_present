"""Harvest *item-level* image crops into data/pool.jsonl.

Hidden tests are single-item crops. Page PNGs teach "dense multi-item layout
= CSAT" — that skew dies when we split on question numbers (24., 22.).

Train pool may still keep some page crops if harvest fails, but the default
path is item bands via pymupdf text positions.

Text on image rows is the *clip* text only (not the whole page), so page OCR
does not duplicate every text-pool item from that sheet. doc_group still
binds the sheet so GroupKFold / frozen split cannot put siblings on both sides.

    python train/build_pool_images.py --replace-images --csat 200 --noncsat 200
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from csatgate.paths import to_repo_rel  # noqa: E402
from train.doc_group import assign_doc_group  # noqa: E402

POOL = ROOT / "data" / "pool.jsonl"
OUT_DIR = ROOT / "data" / "pool_images"
CSAT_YEARS = ("2021", "2022", "2025", "2026")  # not 2027
NOISE = re.compile(
    r"(홀수형|짝수형|이 문제지에 관한 저작권|제\s*\d+\s*교시|5지선다형)"
)
ITEM_HEAD = re.compile(r"^(\d{1,2})\.\s")


def _load_pool(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _degrade(im: Image.Image, rng: random.Random) -> Image.Image:
    """Mild phone-like degrade (aligned with phone_aug v3 / professor samples)."""
    out = im.convert("RGB")
    # ~35% get tilt / brightness; JPEG always stays readable (80–95).
    if rng.random() < 0.35:
        out = out.rotate(rng.uniform(-1.5, 1.5), expand=True, fillcolor=(255, 255, 255))
    if rng.random() < 0.35:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.92, 1.06))
    from io import BytesIO
    buf = BytesIO()
    out.save(buf, format="JPEG", quality=rng.randint(80, 95))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _item_bands(page) -> list[tuple[float, float, int]]:
    """Horizontal bands (y0, y1, qnum) from 'N.' line starts."""
    d = page.get_text("dict")
    hits: list[tuple[float, int]] = []
    for block in d.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = "".join(span.get("text", "") for span in line.get("spans", []))
            m = ITEM_HEAD.match(text.strip())
            if not m:
                continue
            qn = int(m.group(1))
            if qn < 1 or qn > 50:
                continue
            y0 = float(line["bbox"][1])
            hits.append((y0, qn))
    hits.sort(key=lambda t: t[0])
    # dedupe near-duplicate y
    cleaned: list[tuple[float, int]] = []
    for y0, qn in hits:
        if cleaned and abs(cleaned[-1][0] - y0) < 8:
            continue
        cleaned.append((y0, qn))
    bands: list[tuple[float, float, int]] = []
    page_h = float(page.rect.height)
    for i, (y0, qn) in enumerate(cleaned):
        y1 = cleaned[i + 1][0] - 2 if i + 1 < len(cleaned) else page_h * 0.96
        if y1 - y0 < 36:
            continue
        # pad a little above for question number
        y0p = max(0.0, y0 - 4)
        bands.append((y0p, min(page_h, y1), qn))
    return bands


def _save_clip(page, clip: pymupdf.Rect, dest: Path, rng: random.Random, *, degrade: bool) -> Path:
    # render full page then crop in PIL for consistent degrade path
    pix = page.get_pixmap(dpi=140, clip=clip)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.png")
    pix.save(str(tmp))
    im = Image.open(tmp).convert("RGB")
    if degrade:
        im = _degrade(im, rng)
        dest = dest.with_suffix(".jpg")
        im.save(dest, quality=75)
    else:
        if dest.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            dest = dest.with_suffix(".png")
        im.save(dest)
    tmp.unlink(missing_ok=True)
    return dest


def _domain_from_pdf(pdf: Path) -> str:
    name = pdf.stem
    name = re.sub(r"^\d+\s*", "", name)
    name = re.sub(r"_?문제지?$", "", name)
    name = re.sub(r"_?문제$", "", name)
    return name.strip()[:40] or pdf.stem[:40]


# Default CSAT item-crop quotas (sum ≈ 240). 국/영/한 PDFs exist — prior
# flat shuffle starved them because 탐구/제2 file counts dominate.
DEFAULT_CSAT_SUBJECT_QUOTAS: dict[str, int] = {
    "국어": 35,
    "영어": 35,
    "한국사": 30,
    "수학": 40,
    "탐구": 50,
    "제2외국어": 30,
    "직업": 20,
}


def _pdf_subject(pdf: Path) -> str:
    """Map a CSAT/모평 PDF filename to a coarse subject bucket.

    Order matters: ``중국어`` contains the substring ``국어``.
    """
    n = pdf.name
    if any(
        k in n
        for k in (
            "일본", "독일", "중국", "베트남", "한문", "프랑스", "스페인",
            "러시아", "아랍", "외_", "제2",
        )
    ):
        return "제2외국어"
    if "국어" in n:
        return "국어"
    if "영어" in n:
        return "영어"
    if "한국사" in n:
        return "한국사"
    if "수학" in n:
        return "수학"
    if any(
        k in n
        for k in (
            "물리", "화학", "생명", "지구", "지리", "윤리", "경제", "사회",
            "정치", "동아시아", "세계사", "사탐", "과탐", "생활과",
        )
    ):
        return "탐구"
    if any(k in n for k in ("직업", "직탐", "농업", "공업", "상업", "해양", "가정")):
        return "직업"
    return "기타"


def _list_csat_pdfs() -> list[tuple[str, Path]]:
    pdfs: list[tuple[str, Path]] = []
    for y in CSAT_YEARS:
        d = ROOT / "data" / "csat" / y / "pdfs"
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.pdf")):
            if "정답" in p.name:
                continue
            pdfs.append((y, p))
    monk = ROOT / "data" / "monk-cast" / "26-09"
    if monk.is_dir():
        for p in sorted(monk.glob("*.pdf")):
            pdfs.append(("mopyeong_2026_09", p))
    return pdfs


def harvest_csat_items(
    rng: random.Random,
    n: int,
    *,
    subject_quotas: dict[str, int] | None = None,
    max_per_pdf: int = 12,
) -> list[dict]:
    """Harvest CSAT item crops with per-subject quotas.

    Flat shuffle used to starve 국어/영어/한국사 because 탐구·제2 PDF counts
    dominate. Quotas fill those subjects first, then top up to ``n``.
    """
    quotas = dict(subject_quotas or DEFAULT_CSAT_SUBJECT_QUOTAS)
    pdfs = _list_csat_pdfs()
    by_subj: dict[str, list[tuple[str, Path]]] = {}
    for year, pdf in pdfs:
        by_subj.setdefault(_pdf_subject(pdf), []).append((year, pdf))
    for bucket in by_subj.values():
        rng.shuffle(bucket)

    out: list[dict] = []
    seen_q: set[tuple[str, int]] = set()  # (pdf.name, qn)
    per_pdf: Counter = Counter()
    # Cache open band lists so round-robin passes do not re-parse PDFs.
    band_cache: dict[str, list[dict]] = {}

    def _bands_for(year: str, pdf: Path) -> list[dict]:
        key = str(pdf.resolve())
        if key in band_cache:
            return band_cache[key]
        rows: list[dict] = []
        try:
            doc = pymupdf.open(pdf)
        except Exception:
            band_cache[key] = rows
            return rows
        domain = _domain_from_pdf(pdf)
        subject = _pdf_subject(pdf)
        try:
            pages = list(range(doc.page_count))
            rng.shuffle(pages)
            for pi in pages:
                page = doc.load_page(pi)
                bands = _item_bands(page)
                if not bands:
                    continue
                rng.shuffle(bands)
                for y0, y1, qn in bands:
                    rect = pymupdf.Rect(
                        page.rect.width * 0.04, y0,
                        page.rect.width * 0.96, y1,
                    )
                    text = (page.get_text("text", clip=rect) or "").strip()
                    if len(text) < 40 or NOISE.search(text[:40]):
                        continue
                    rows.append({
                        "year": year,
                        "pdf": pdf,
                        "pi": pi,
                        "qn": qn,
                        "y0": y0,
                        "y1": y1,
                        "text": text,
                        "domain": domain,
                        "subject": subject,
                        "page_width": float(page.rect.width),
                    })
        finally:
            doc.close()
        band_cache[key] = rows
        return rows

    def _take_from(year: str, pdf: Path, want: int) -> int:
        if want <= 0:
            return 0
        got = 0
        for band in _bands_for(year, pdf):
            if got >= want or per_pdf[pdf.name] >= max_per_pdf:
                break
            key = (pdf.name, band["qn"])
            if key in seen_q:
                continue
            # Re-open just this page to render the clip.
            try:
                doc = pymupdf.open(pdf)
                page = doc.load_page(band["pi"])
                rect = pymupdf.Rect(
                    band["page_width"] * 0.04, band["y0"],
                    band["page_width"] * 0.96, band["y1"],
                )
                idx = len(out)
                degrade = idx % 2 == 1
                ext = "jpg" if degrade else "png"
                dest = OUT_DIR / "csat" / f"item_csat_{idx:04d}_q{band['qn']}.{ext}"
                dest = _save_clip(page, rect, dest, rng, degrade=degrade)
                doc.close()
            except Exception:
                try:
                    doc.close()
                except Exception:
                    pass
                continue
            src = (
                f"kice_{year}_image" if str(year).isdigit()
                else f"{year}_image"
            )
            rel = to_repo_rel(dest, root=ROOT)
            row = {
                "id": f"pool_img_csat_{idx:04d}_q{band['qn']}",
                "text": f"[ITEM_IMAGE] {band['domain']} q{band['qn']}",
                "ocr_text": band["text"][:4000],
                "gold": "CSAT",
                "source": src,
                "group": "kice_csat" if str(year).isdigit() else "mopyeong",
                "domain": band["domain"],
                "subject_bucket": band["subject"],
                "type": "image",
                "unit": "item",
                "image_path": rel,
                "image_path_rel": rel,
                "note": f"from {pdf.name} page={band['pi']} q={band['qn']}",
            }
            assign_doc_group(row)
            seen_q.add(key)
            per_pdf[pdf.name] += 1
            out.append(row)
            got += 1
        return got

    def _fill_bucket(bucket: str, want: int) -> None:
        pool = list(by_subj.get(bucket, []))
        if want <= 0:
            return
        if not pool:
            print(f"[harvest] no PDFs for subject={bucket}", file=sys.stderr)
            return
        got = 0
        while got < want:
            progressed = False
            for year, pdf in pool:
                if got >= want:
                    break
                if per_pdf[pdf.name] >= max_per_pdf:
                    continue
                took = _take_from(year, pdf, min(3, want - got))
                if took:
                    got += took
                    progressed = True
            if not progressed:
                break
        if got < want:
            print(
                f"[harvest] shortfall subject={bucket}: want {want} got {got}",
                file=sys.stderr,
            )

    for bucket, want in quotas.items():
        if len(out) >= n:
            break
        _fill_bucket(bucket, min(want, n - len(out)))

    if len(out) < n:
        leftover = [bp for b in by_subj.values() for bp in b]
        rng.shuffle(leftover)
        while len(out) < n:
            progressed = False
            for year, pdf in leftover:
                if len(out) >= n:
                    break
                if per_pdf[pdf.name] >= max_per_pdf:
                    continue
                if _take_from(year, pdf, min(2, n - len(out))):
                    progressed = True
            if not progressed:
                break

    by = Counter(r.get("subject_bucket", "?") for r in out)
    print(f"[harvest] CSAT subject mix: {dict(by)}", file=sys.stderr)
    return out


def _noncsat_pdf_sources() -> list[tuple[Path, str, str]]:
    """(pdf, source, group) for CPA / 검정고시 — not 산인공 실기 안내문."""
    out: list[tuple[Path, str, str]] = []
    cpa_dirs = [ROOT / "data" / "cpa" / "pdfs", ROOT / "data" / "cpa"]
    seen: set[str] = set()
    for d in cpa_dirs:
        if not d.is_dir():
            continue
        for pdf in sorted(d.glob("*.pdf")):
            key = pdf.resolve().as_posix()
            if key in seen:
                continue
            seen.add(key)
            stem = pdf.stem.lower()
            src = "cpa1_image" if "cpa1" in stem or "교시" in pdf.stem else "cpa2_image"
            if "cpa1" in stem or re.search(r"cpa1_|1교시|2교시|3교시|경영학|회계학|기업법", pdf.stem):
                src = "cpa1_image"
            elif "cpa2" in stem or re.search(r"cpa2_|세법|재무|원가|감사", pdf.stem):
                src = "cpa2_image"
            out.append((pdf, src, "cpa"))
    for year in ("2025", "2026"):
        ged = ROOT / "data" / "검정고시" / year / "pdfs"
        if not ged.is_dir():
            continue
        for pdf in sorted(ged.glob("*.pdf")):
            out.append((pdf, f"geomjeonggosi_{year}_image", "geomjeonggosi"))
    return out


def harvest_noncsat_items(rng: random.Random, n: int) -> list[dict]:
    """Item crops from CPA + 검정고시 PDFs (MCQ). 산인공 실기 PDF는 쓰지 않음."""
    catalog = _noncsat_pdf_sources()
    rng.shuffle(catalog)
    # Prefer roughly half CPA / half 검정고시 when both exist.
    cpa = [(p, s, g) for p, s, g in catalog if g == "cpa"]
    ged = [(p, s, g) for p, s, g in catalog if g == "geomjeonggosi"]
    ordered: list[tuple[Path, str, str]] = []
    # interleave
    for i in range(max(len(cpa), len(ged))):
        if i < len(cpa):
            ordered.append(cpa[i])
        if i < len(ged):
            ordered.append(ged[i])
    if not ordered:
        ordered = catalog

    out: list[dict] = []
    for pdf, source, group in ordered:
        if len(out) >= n:
            break
        try:
            doc = pymupdf.open(pdf)
        except Exception:
            continue
        if doc.page_count < 1:
            doc.close()
            continue
        page_order = list(range(min(doc.page_count, 8)))
        if len(page_order) > 1:
            page_order = page_order[1:] + page_order[:1]
        got = False
        for pi in page_order:
            if len(out) >= n:
                break
            page = doc.load_page(pi)
            bands = _item_bands(page)
            if not bands:
                continue
            targets = list(bands)
            rng.shuffle(targets)
            for y0, y1, qn in targets[:4]:
                if len(out) >= n:
                    break
                rect = pymupdf.Rect(
                    page.rect.width * 0.04, y0,
                    page.rect.width * 0.96, y1,
                )
                text = (page.get_text("text", clip=rect) or "").strip()
                # Require real MCQ-ish clip text (circled or numbered choice).
                if len(text) < 40:
                    continue
                if not re.search(r"[①②③④⑤]", text) and not re.search(
                    r"(?m)^\s*[1-5]\s*[\.\)]\s*\S", text
                ):
                    # 검정/CPA stems sometimes put choices below the band — keep
                    # if question stem markers exist.
                    if not re.search(r"(값은|것은|고르시오|해당|옳은|적절)", text):
                        continue
                degrade = len(out) % 2 == 0
                ext = "jpg" if degrade else "png"
                qtag = f"q{qn}" if qn else "p"
                dest = OUT_DIR / "noncsat" / f"item_non_{len(out):04d}_{qtag}.{ext}"
                try:
                    dest = _save_clip(page, rect, dest, rng, degrade=degrade)
                except Exception:
                    continue
                rel = to_repo_rel(dest, root=ROOT)
                row = {
                    "id": f"pool_img_non_{len(out):04d}",
                    "text": f"[ITEM_IMAGE] {pdf.stem[:40]}",
                    "ocr_text": text[:4000],
                    "gold": "NONCSAT",
                    "source": source,
                    "group": group,
                    "domain": pdf.stem[:60],
                    "type": "image",
                    "unit": "item",
                    "image_path": rel,
                    "image_path_rel": rel,
                    "note": f"from {pdf.name} page={pi} q={qn}",
                }
                assign_doc_group(row)
                out.append(row)
                got = True
                break
            if got:
                break
        doc.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(POOL))
    ap.add_argument("--csat", type=int, default=240,
                    help="max CSAT item crops (subject quotas fill first)")
    ap.add_argument("--noncsat", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replace-images", action="store_true",
                    help="drop existing type=image rows before append")
    ap.add_argument("--noncsat-only", action="store_true",
                    help="replace only NONCSAT/saningong images; keep CSAT crops")
    ap.add_argument("--clear-csat-dir", action="store_true",
                    help="delete data/pool_images/csat/* before harvest")
    ap.add_argument("--clear-noncsat-dir", action="store_true",
                    help="delete data/pool_images/noncsat/* before harvest")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    pool_path = Path(args.pool)
    rows = _load_pool(pool_path)
    if args.noncsat_only:
        rows = [
            r for r in rows
            if not (
                (r.get("type") == "image" or str(r.get("id", "")).startswith("pool_img_non"))
                and (
                    str(r.get("gold")) == "NONCSAT"
                    or str(r.get("source", "")).startswith("saningong")
                    or str(r.get("id", "")).startswith("pool_img_non")
                )
            )
        ]
    elif args.replace_images:
        rows = [r for r in rows if r.get("type") != "image"]
    else:
        rows = [r for r in rows if not str(r.get("id", "")).startswith("pool_img_")]

    for r in rows:
        assign_doc_group(r)

    n_csat_png = sum(1 for _ in (ROOT / "data" / "csat").rglob("*.png"))
    n_cpa_pdf = len(list((ROOT / "data" / "cpa").rglob("*.pdf")))
    n_ged_pdf = len(list((ROOT / "data" / "검정고시").rglob("*.pdf")))
    n_monk_pdf = len(list((ROOT / "data" / "monk-cast" / "26-09").glob("*.pdf")))
    print(
        f"disk assets: csat_png={n_csat_png} cpa_pdf={n_cpa_pdf} "
        f"geomjeong_pdf={n_ged_pdf} mopyeong_pdf={n_monk_pdf}",
        file=sys.stderr,
    )

    if args.clear_csat_dir and (OUT_DIR / "csat").is_dir():
        import shutil
        shutil.rmtree(OUT_DIR / "csat")
        print(f"cleared {OUT_DIR / 'csat'}", file=sys.stderr)
    if args.clear_noncsat_dir and (OUT_DIR / "noncsat").is_dir():
        import shutil
        shutil.rmtree(OUT_DIR / "noncsat")
        print(f"cleared {OUT_DIR / 'noncsat'}", file=sys.stderr)

    csat: list[dict] = []
    if not args.noncsat_only:
        csat = harvest_csat_items(rng, args.csat)
    non = harvest_noncsat_items(rng, args.noncsat)
    print(f"harvested ITEM crops: CSAT {len(csat)} / NONCSAT {len(non)}",
          file=sys.stderr)
    if (not args.noncsat_only and len(csat) < max(20, args.csat // 5)) or \
            len(non) < max(20, args.noncsat // 5):
        print(
            "⚠ few item crops — check PDFs under data/csat/*/pdfs, "
            "data/cpa/, data/검정고시/",
            file=sys.stderr,
        )

    rows.extend(csat)
    rows.extend(non)
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    with pool_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_t = Counter(r.get("type", "text") for r in rows)
    by_g = Counter(r.get("gold") for r in rows)
    by_u = Counter(r.get("unit", "page?" if r.get("type") == "image" else "text") for r in rows)
    by_s = Counter(r.get("source") for r in rows if r.get("type") == "image")
    print(f"wrote {len(rows)} → {pool_path}", file=sys.stderr)
    print(f"type={dict(by_t)} gold={dict(by_g)} unit={dict(by_u)}", file=sys.stderr)
    print(f"image sources={dict(by_s)}", file=sys.stderr)
    print(f"images on disk → {OUT_DIR}", file=sys.stderr)


if __name__ == "__main__":
    main()
