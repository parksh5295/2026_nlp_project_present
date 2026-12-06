"""Organize KICE CSAT years: PDFs + per-question JSONL + page images.

    python train/prepare_kice_csat.py
    python train/prepare_kice_csat.py --years 2025,2026,2027
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
CSAT_ROOT = ROOT / "data" / "csat"

NOISE_LINE = re.compile(
    r"^(?:"
    r"홀수형|짝수형|"
    r"이 문제지에 관한 저작권.*|"
    r"20\d{2}학년도.*|"
    r"제\s*\d+\s*교시|"
    r"5지선다형|단답형|"
    r"\d{1,3}"
    r")\s*$"
)
Q_START = re.compile(r"(?m)^(\d{1,2})\.(?!\d)\s*")
PASSAGE = re.compile(
    r"(?ms)"
    r"\[(\d+)\s*[～~\-]\s*(\d+)\]\s*"
    r"(.*?)(?=^\d{1,2}\.(?!\d)\s|\[\d+\s*[～~\-]\s*\d+\]|\Z)",
)


def extract_pdf_text(pdf: Path) -> str:
    doc = pymupdf.open(pdf)
    parts = [doc.load_page(i).get_text("text") or "" for i in range(doc.page_count)]
    doc.close()
    return "\n".join(parts)


def clean_block(text: str) -> str:
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            lines.append("")
            continue
        if NOISE_LINE.match(s):
            continue
        lines.append(ln.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _is_form_restart(text: str, match: re.Match[str], last: int) -> bool:
    if last < 10:
        return False
    ctx_before = text[max(0, match.start() - 120): match.start()]
    ctx_after = text[match.start(): match.start() + 60]
    if "짝수형" in ctx_before or "짝수형" in ctx_after:
        return True
    if last in (20, 30, 45):
        return True
    return False


def split_questions(text: str) -> list[tuple[int, str]]:
    matches = list(Q_START.finditer(text))
    if not matches:
        return []

    chosen: list[tuple[int, int]] = []
    last = 0
    started = False
    for m in matches:
        n = int(m.group(1))
        if not started:
            if n != 1:
                continue
            started = True
            last = 1
        else:
            if n == 1 and _is_form_restart(text, m, last):
                break
            # allow small gaps (figure-only items often missing from text layer)
            if n == last + 1:
                last = n
            elif last + 2 <= n <= last + 5 and n <= 45:
                last = n
            else:
                continue
        chosen.append((n, m.start()))

    if not chosen:
        return []

    starts = [s for _, s in chosen]
    resolved = []
    for i, (n, start) in enumerate(chosen):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        resolved.append((n, start, end))

    form_start, form_end = resolved[0][1], resolved[-1][2]
    lead = max(0, form_start - 8000)
    window = text[lead:form_end]
    offset = lead
    passages: list[tuple[int, int, str, int]] = []
    for m in PASSAGE.finditer(window):
        lo, hi = int(m.group(1)), int(m.group(2))
        body = clean_block(m.group(0))
        if len(body) >= 20:
            passages.append((lo, hi, body, offset + m.end()))

    out: list[tuple[int, str]] = []
    for n, start, end in resolved:
        body = clean_block(text[start:end])
        if len(body) < 8:
            continue
        pref = [p for lo, hi, p, pend in passages if lo <= n <= hi and pend <= start]
        full = f"{pref[-1]}\n\n{body}" if pref else body
        out.append((n, full))
    return out


def domain_from_pdf(pdf: Path) -> str:
    stem = pdf.stem
    stem = re.sub(r"^\d+교시_", "", stem)
    stem = re.sub(r"_?(홀수형|짝수형|홀수|짝수|홀|짝)$", "", stem)
    stem = re.sub(r"_?(문제지|문제)$", "", stem)
    stem = re.sub(r"영역$", "", stem)
    stem = re.sub(r"^\d+\s*", "", stem).strip()
    # 과탐(물리학 I) / 사탐(...) / 직탐(...)
    m = re.match(r"^(?:과탐|사탐|직탐|탐구|한국사)\((.+)\)$", stem)
    if m:
        stem = m.group(1).strip()
    stem = stem.replace(" II)", "Ⅱ)").replace(" I)", "Ⅰ)")
    stem = stem.replace(" II", "Ⅱ").replace(" I", "Ⅰ")
    return stem


def _safe_name(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", name)


def _decode_zip_member(name: str) -> str:
    """Korean ZIP entries are often CP949 stored as CP437."""
    for enc in ("cp949", "euc-kr"):
        try:
            return name.encode("cp437").decode(enc)
        except UnicodeError:
            continue
    return name


def _is_even_form(name: str) -> bool:
    stem = Path(name).stem
    if any(k in name for k in ("짝수형", "짝수")):
        return True
    if stem.endswith("_짝") or stem.endswith("(짝)"):
        return True
    return False


def _is_skip_pdf(name: str) -> bool:
    if not name.lower().endswith(".pdf"):
        return True
    if "정답" in name:
        return True
    if _is_even_form(name):
        return True
    # listening script / audio booklet, not exam items
    if any(k in name for k in ("음성", "듣기평가", "듣기 평가", "대본")):
        return True
    return False


def _normalize_pdf_filename(name: str) -> str:
    name = name.replace("_홀수형", "").replace("_홀수", "")
    name = name.replace("(홀수형)", "").replace("(홀수)", "")
    name = re.sub(r"영역_문제지\.pdf$", "_문제.pdf", name)
    if name.endswith("_문제지.pdf"):
        name = name.replace("_문제지.pdf", "_문제.pdf")
    if name.endswith("영역.pdf"):
        name = name.replace("영역.pdf", "_문제.pdf")
    return _safe_name(name)


def organize_year(year_dir: Path) -> Path:
    """Normalize downloads into year_dir/pdfs (홀수형 only). Return pdfs dir."""
    pdf_dir = year_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    for p in list(year_dir.rglob("*")):
        if p.is_file() and "정답" in p.name:
            p.unlink()
            print(f"[{year_dir.name}] deleted answer {p.name}")

    raw_pdfs = [p for p in year_dir.glob("*.pdf") if p.parent == year_dir]
    raw_zips = [p for p in year_dir.glob("*.zip") if p.parent == year_dir]
    existing = list(pdf_dir.glob("*.pdf"))
    if existing and not raw_pdfs and not raw_zips:
        return pdf_dir

    for p in sorted(raw_pdfs):
        if _is_skip_pdf(p.name):
            print(f"[{year_dir.name}] drop {p.name}")
            p.unlink()
            continue
        dest = pdf_dir / _normalize_pdf_filename(p.name)
        if not dest.exists():
            shutil.copy2(p, dest)
        p.unlink()
        print(f"[{year_dir.name}] pdf -> {dest.name}")

    for zpath in sorted(raw_zips):
        if "정답" in zpath.name:
            zpath.unlink()
            continue
        n_out = 0
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                raw_name = Path(info.filename).name
                base = _decode_zip_member(raw_name)
                if _is_skip_pdf(base):
                    continue
                out = pdf_dir / _normalize_pdf_filename(base)
                # avoid clobber if odd+even decoded oddly — keep first
                if out.exists():
                    continue
                out.write_bytes(zf.read(info))
                n_out += 1
        zpath.unlink()
        print(f"[{year_dir.name}] extracted {zpath.name} -> {n_out} pdfs")

    return pdf_dir


def write_items(year: str, pdf_dir: Path, year_dir: Path) -> int:
    items: list[dict] = []
    by_domain: dict[str, int] = {}
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        domain = domain_from_pdf(pdf)
        pairs = split_questions(extract_pdf_text(pdf))
        by_domain[domain] = len(pairs)
        slug = re.sub(r"[^0-9A-Za-z가-힣]+", "_", domain)[:40]
        for qnum, body in pairs:
            items.append({
                "id": f"csat{year}_{slug}_q{qnum:02d}",
                "text": body[:12000],
                "gold": "CSAT",
                "source": f"kice_{year}",
                "group": f"kice_{year}",
                "domain": domain,
                "qnum": qnum,
                "pdf": str(pdf.resolve().relative_to(ROOT).as_posix()),
            })

    out_jsonl = year_dir / "items.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"[{year}] pdfs={len(list(pdf_dir.glob('*.pdf')))} questions={len(items)}")
    for d, n in sorted(by_domain.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {n:>3}  {d}")
    print(f"[{year}] wrote {out_jsonl}")
    return len(items)


def render_images(pdf_dir: Path, year_dir: Path, *, max_pages: int = 40) -> int:
    img_root = year_dir / "images"
    img_root.mkdir(parents=True, exist_ok=True)
    pages_total = 0
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        dest = img_root / pdf.stem
        existing = list(dest.glob("page_*.png")) if dest.is_dir() else []
        if existing:
            pages_total += len(existing)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        try:
            doc = pymupdf.open(pdf)
            n = min(doc.page_count, max_pages)
            for i in range(n):
                pix = doc.load_page(i).get_pixmap(
                    matrix=pymupdf.Matrix(2, 2), alpha=False)
                pix.save(dest / f"page_{i + 1:03d}.png")
                pages_total += 1
            doc.close()
        except Exception as exc:
            print(f"image fail {pdf.name}: {exc}")
    print(f"[{year_dir.name}] images pages={pages_total} -> {img_root}")
    return pages_total


def process_year(year: str, *, do_images: bool = True) -> None:
    year_dir = CSAT_ROOT / year
    if not year_dir.is_dir():
        print(f"[{year}] missing {year_dir}")
        return
    pdf_dir = organize_year(year_dir)
    if not list(pdf_dir.glob("*.pdf")):
        print(f"[{year}] no PDFs")
        return
    write_items(year, pdf_dir, year_dir)
    if do_images:
        render_images(pdf_dir, year_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2021,2022,2025,2026,2027")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()
    years = [y.strip() for y in args.years.split(",") if y.strip()]
    for y in years:
        process_year(y, do_images=not args.no_images)


if __name__ == "__main__":
    main()
