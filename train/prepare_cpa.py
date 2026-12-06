"""Organize 공인회계사·세무사 PDFs → per-question JSONL (NONCSAT / pro_license).

Handles:
  - CPA 1차 객관식 (1. 2. …, multi-subject booklet OK)
  - 세무사/회계사 2차형 서술 (【문제N】)
  - zip 안의 PDF 자동 전개

    python train/prepare_cpa.py
    python train/prepare_cpa.py --no-unzip
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from train.prepare_kice_csat import (  # noqa: E402
    Q_START,
    _decode_zip_member,
    clean_block,
    extract_pdf_text,
)

ROOT = Path(__file__).resolve().parent.parent
CPA_ROOT = ROOT / "data" / "cpa"
PDF_DIR = CPA_ROOT / "pdfs"
ITEMS_PATH = CPA_ROOT / "items.jsonl"

SUBJECTS = (
    "경영학",
    "경제원론",
    "기업법",
    "세법개론",
    "회계학",
    "상법",
    "세법",
    "재무관리",
    "회계감사",
    "원가관리회계",
    "원가회계",
    "재무회계1",
    "재무회계2",
    "재무회계",
)

ESSAY_Q = re.compile(r"【\s*문제\s*(\d+)\s*】")
YEAR_RE = re.compile(r"(20\d{2})")
YEAR2_RE = re.compile(r"(?<!\d)(\d{2})\s*년")
STAGE2_RE = re.compile(r"문제\s*\(\s*20\d{2}\s*-\s*2\s*\)")


def _safe_name(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", name)


def _year_from_name(name: str) -> str:
    m = YEAR_RE.search(name)
    if m:
        return m.group(1)
    m = YEAR2_RE.search(name)
    if m:
        return f"20{m.group(1)}"
    return "unk"


def _domain_from_name(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"_?문제.*$", "", stem)
    stem = re.sub(r"\(1형\).*", "", stem)
    stem = re.sub(r"_?\(최종\).*", "", stem)
    stem = re.sub(r"^_\d+\.", "", stem)
    stem = re.sub(r"^\d+교시\s*", "", stem)
    stem = re.sub(r"^\d+-\d+\s*", "", stem)
    stem = stem.replace("_", " ").strip()
    for subj in SUBJECTS:
        if subj in stem:
            return subj
    return stem[:40] or "unk"


def _is_answer_pdf(name: str) -> bool:
    return any(k in name for k in ("정답", "가답안", "답안"))


def _is_essay_pdf(name: str) -> bool:
    if STAGE2_RE.search(name):
        return True
    # 1-1 세법 문제(2024-2).pdf style
    if re.search(r"\(\s*20\d{2}\s*-\s*2\s*\)", name):
        return True
    return False


def unzip_archives(src_dir: Path, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for zpath in sorted(src_dir.glob("*.zip")):
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                raw = info.filename
                name = _decode_zip_member(raw)
                base = Path(name).name
                if not base.lower().endswith(".pdf"):
                    continue
                if _is_answer_pdf(base):
                    continue
                year = _year_from_name(zpath.name + " " + base)
                out = dest / f"cpa1_{year}_{_safe_name(base)}"
                if out.is_file() and out.stat().st_size > 100:
                    continue
                out.write_bytes(zf.read(info))
                n += 1
                print(f"[unzip] {zpath.name} → {out.name}")
    return n


def collect_loose_pdfs(src_dir: Path, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for pdf in sorted(src_dir.glob("*.pdf")):
        if pdf.parent != src_dir:
            continue
        if _is_answer_pdf(pdf.name):
            continue
        year = _year_from_name(pdf.name)
        if _is_essay_pdf(pdf.name):
            prefix = f"cpa2_{year}"
        else:
            prefix = f"cpa1_{year}"
        out = dest / f"{prefix}_{_safe_name(pdf.name)}"
        if out.is_file() and out.stat().st_size > 100:
            # refresh if source newer
            if out.stat().st_mtime >= pdf.stat().st_mtime:
                continue
        shutil.copy2(pdf, out)
        n += 1
        print(f"[copy] {pdf.name} → {out.name}")
    return n


def _guess_domain_near(text: str, pos: int) -> str:
    window = text[max(0, pos - 400): pos + 80]
    # prefer later (closer) subject hit
    best = ""
    best_i = -1
    for subj in SUBJECTS:
        i = window.rfind(subj)
        if i > best_i:
            best_i = i
            best = subj
    return best


def split_cpa1_questions(text: str) -> list[tuple[str, int, str]]:
    """Multi-subject aware MCQ split. Returns (domain, qnum, body)."""
    matches = list(Q_START.finditer(text))
    if not matches:
        return []

    sections: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    last = 0
    started = False
    for m in matches:
        n = int(m.group(1))
        if not started:
            if n != 1:
                continue
            started = True
            last = 1
            current.append((n, m.start()))
            continue
        if n == 1 and last >= 10:
            sections.append(current)
            current = [(n, m.start())]
            last = 1
            continue
        if n == last + 1:
            last = n
            current.append((n, m.start()))
        elif last + 2 <= n <= last + 5 and n <= 50:
            last = n
            current.append((n, m.start()))
    if current:
        sections.append(current)

    out: list[tuple[str, int, str]] = []
    for si, sec in enumerate(sections):
        starts = [s for _, s in sec]
        domain = _guess_domain_near(text, starts[0]) or "unk"
        next_sec_start = (
            sections[si + 1][0][1] if si + 1 < len(sections) else len(text)
        )
        for i, (n, start) in enumerate(sec):
            end = starts[i + 1] if i + 1 < len(starts) else next_sec_start
            body = clean_block(text[start:end])
            if len(body) < 20:
                continue
            out.append((domain, n, body))
    return out


def split_essay_questions(text: str) -> list[tuple[int, str]]:
    matches = list(ESSAY_Q.finditer(text))
    if not matches:
        return []
    out: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        n = int(m.group(1))
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = clean_block(text[start:end])
        if len(body) < 40:
            continue
        out.append((n, body))
    return out


def process_pdf(pdf: Path) -> list[dict]:
    name = pdf.name
    year = _year_from_name(name)
    stem_domain = _domain_from_name(name)
    try:
        text = extract_pdf_text(pdf)
    except Exception as exc:
        print(f"[skip] extract fail {name}: {exc}")
        return []
    if len(text.strip()) < 200:
        print(f"[skip] empty/scan {name} ({len(text)} chars)")
        return []

    items: list[dict] = []
    rel = str(pdf.resolve().relative_to(ROOT).as_posix())

    if name.startswith("cpa2_") or _is_essay_pdf(name):
        pairs = split_essay_questions(text)
        source = f"cpa2_{year}"
        group = "cpa2"
        domain = stem_domain
        for qnum, body in pairs:
            slug = re.sub(r"[^0-9A-Za-z가-힣]+", "_", domain)[:40]
            items.append({
                "id": f"cpa2_{year}_{slug}_q{qnum:02d}",
                "text": body[:12000],
                "gold": "NONCSAT",
                "source": source,
                "group": group,
                "domain": domain,
                "slot": "pro_license",
                "exam": "cpa2",
                "year": year,
                "qnum": qnum,
                "pdf": rel,
            })
        print(f"[cpa2] {name}: {len(items)} essay  domain={domain}")
        return items

    # CPA 1차 MCQ
    triples = split_cpa1_questions(text)
    source = f"cpa1_{year}"
    group = "cpa1"
    # if filename has a single clear subject, prefer it when section domain is unk
    for domain, qnum, body in triples:
        dom = domain if domain and domain != "unk" else stem_domain
        slug = re.sub(r"[^0-9A-Za-z가-힣]+", "_", dom)[:40]
        items.append({
            "id": f"cpa1_{year}_{slug}_q{qnum:02d}",
            "text": body[:12000],
            "gold": "NONCSAT",
            "source": source,
            "group": group,
            "domain": dom,
            "slot": "pro_license",
            "exam": "cpa1",
            "year": year,
            "qnum": qnum,
            "pdf": rel,
        })
    # de-dupe ids within one PDF (두 과목이 같은 도메인으로 잡힌 경우)
    seen: set[str] = set()
    uniq: list[dict] = []
    for it in items:
        base = it["id"]
        if base in seen:
            it = dict(it)
            it["id"] = f"{base}_{len(uniq):03d}"
        seen.add(it["id"])
        uniq.append(it)
    by_dom: dict[str, int] = {}
    for it in uniq:
        by_dom[it["domain"]] = by_dom.get(it["domain"], 0) + 1
    print(f"[cpa1] {name}: {len(uniq)} mcq  {by_dom}")
    return uniq


def write_items(pdf_dir: Path, out_path: Path) -> int:
    items: list[dict] = []
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        items.extend(process_pdf(pdf))

    # global id de-dupe (same subject/year across booklet splits)
    seen: set[str] = set()
    final: list[dict] = []
    for it in items:
        iid = it["id"]
        if iid in seen:
            it = dict(it)
            it["id"] = f"{iid}_{len(final):04d}"
        seen.add(it["id"])
        final.append(it)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for it in final:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    by_src: dict[str, int] = {}
    for it in final:
        by_src[it["source"]] = by_src.get(it["source"], 0) + 1
    print(f"[cpa] wrote {len(final)} → {out_path}")
    for k, v in sorted(by_src.items()):
        print(f"  {v:>4}  {k}")
    return len(final)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-unzip", action="store_true")
    ap.add_argument("--cpa-root", default=str(CPA_ROOT))
    args = ap.parse_args()
    root = Path(args.cpa_root)
    pdf_dir = root / "pdfs"
    items_path = root / "items.jsonl"

    if not args.no_unzip:
        unzip_archives(root, pdf_dir)
    collect_loose_pdfs(root, pdf_dir)
    if not list(pdf_dir.glob("*.pdf")):
        raise SystemExit(f"no PDFs under {pdf_dir}")
    write_items(pdf_dir, items_path)


if __name__ == "__main__":
    main()
