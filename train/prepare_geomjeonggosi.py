"""Organize high-school 검정고시 PDFs → per-question JSONL + page images (NONCSAT).

    python train/prepare_geomjeonggosi.py
    python train/prepare_geomjeonggosi.py --years 2025,2026
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from train.prepare_kice_csat import (
    extract_pdf_text,
    render_images,
    split_questions,
)

ROOT = Path(__file__).resolve().parent.parent
GED_ROOT = ROOT / "data" / "검정고시"


def domain_from_pdf(pdf: Path) -> str:
    stem = pdf.stem
    # 2026년도_2차시험_고졸학력_국어_문제 / 25년도 제2회 고졸 국어 문제
    stem = re.sub(r"_?문제$", "", stem)
    stem = re.sub(r"^20\d{2}년도[_ ]?\d*차시험[_ ]?", "", stem)
    stem = re.sub(r"^\d{2}년도\s*제\d+회\s*", "", stem)
    stem = re.sub(r"^고졸(?:학력)?[_ ]?", "", stem)
    stem = stem.replace("_", " ").strip()
    # normalize spacing around middot
    stem = stem.replace("기술가정", "기술·가정")
    return stem


def _safe_name(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", name)


def _normalize_pdf_filename(name: str) -> str:
    """Collapse year naming variants → '{domain}_문제.pdf'."""
    domain = domain_from_pdf(Path(name))
    return _safe_name(f"{domain}_문제.pdf")


def organize_year(year_dir: Path) -> Path:
    pdf_dir = year_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    for p in list(year_dir.rglob("*")):
        if p.is_file() and "정답" in p.name:
            p.unlink()
            print(f"[{year_dir.name}] deleted answer {p.name}")

    raw_pdfs = [p for p in year_dir.glob("*.pdf") if p.parent == year_dir]
    existing = list(pdf_dir.glob("*.pdf"))
    if existing and not raw_pdfs:
        return pdf_dir

    for p in sorted(raw_pdfs):
        if not p.name.lower().endswith(".pdf") or "정답" in p.name:
            print(f"[{year_dir.name}] drop {p.name}")
            p.unlink()
            continue
        dest = pdf_dir / _normalize_pdf_filename(p.name)
        if not dest.exists():
            shutil.copy2(p, dest)
        p.unlink()
        print(f"[{year_dir.name}] pdf -> {dest.name}")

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
                "id": f"ged{year}_{slug}_q{qnum:02d}",
                "text": body[:12000],
                "gold": "NONCSAT",
                "source": f"geomjeonggosi_{year}",
                "group": "geomjeonggosi",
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


def process_year(year: str, *, do_images: bool = True) -> None:
    year_dir = GED_ROOT / year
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
    ap.add_argument("--years", default="2025,2026")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()
    years = [y.strip() for y in args.years.split(",") if y.strip()]
    for y in years:
        process_year(y, do_images=not args.no_images)


if __name__ == "__main__":
    main()
