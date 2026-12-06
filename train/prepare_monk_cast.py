"""Extract 학평/모평 question PDFs under data/monk-cast → items.jsonl.

Layout expected:
  data/monk-cast/26-09/*.pdf   → 2026-09 평가원 모평 (CSAT)
  data/monk-cast/26-10/*.pdf   → 2026-10 전국연합학력평가 (CSAT)

    python train/prepare_monk_cast.py
    python train/prepare_monk_cast.py --sessions 26-09,26-10

Holdout rule (docs/LABEL_BOUNDARY.md):
  pool ← 26-09 모평
  dev  ← 26-10 학평  (rebuild_devset hakpyeong_text)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from prepare_kice_csat import (  # noqa: E402
    domain_from_pdf,
    extract_pdf_text,
    render_images,
    split_questions,
)

MONK = ROOT / "data" / "monk-cast"

# session folder → (kind, source, group, year_label)
SESSION_META = {
    "26-09": {
        "kind": "mopyeong",
        "source": "mopyeong_2026_09",
        "group": "mopyeong",
        "label": "2026-09 평가원 모평",
        "pool": True,
    },
    "26-10": {
        "kind": "hakpyeong",
        "source": "hakpyeong_2026_10",
        "group": "hakpyeong",
        "label": "2026-10 전국연합학력평가",
        "pool": False,  # dev holdout
    },
}


def _domain(pdf: Path) -> str:
    """Filename stems are already short (국어_화작, 과탐_물1, …)."""
    stem = pdf.stem.strip()
    # normalize common abbreviations toward readable domain tags
    repl = {
        "국어_화작": "국어(화법과작문)",
        "국어_언매": "국어(언어와매체)",
        "국어_화법과작문": "국어(화법과작문)",
        "국어_언어와매체": "국어(언어와매체)",
        "수학_확통": "수학(확률과통계)",
        "수학_확률과통계": "수학(확률과통계)",
        "수학_미적": "수학(미적분)",
        "수학_미적분": "수학(미적분)",
        "수학_기하": "수학(기하)",
        "과탐_물1": "물리학Ⅰ",
        "과탐_물2": "물리학Ⅱ",
        "과탐_화1": "화학Ⅰ",
        "과탐_화2": "화학Ⅱ",
        "과탐_생1": "생명과학Ⅰ",
        "과탐_생2": "생명과학Ⅱ",
        "과탐_지구1": "지구과학Ⅰ",
        "과탐_지구2": "지구과학Ⅱ",
        "과탐_지1": "지구과학Ⅰ",
        "과탐_지2": "지구과학Ⅱ",
        "사탐_사문": "사회·문화",
        "사탐_사회문화": "사회·문화",
        "사탐_생윤": "생활과 윤리",
        "사탐_생명과윤리": "생활과 윤리",
        "사탐_윤사": "윤리와 사상",
        "사탐_윤리와사상": "윤리와 사상",
        "사탐_정법": "정치와 법",
        "사탐_정치와법": "정치와 법",
    }
    if stem in repl:
        return repl[stem]
    if stem.startswith("사탐_"):
        return stem[3:]
    if stem.startswith("직탐_"):
        return stem[3:]
    if stem.startswith("외_") or stem.startswith("외국어_"):
        return stem
    # fall back to KICE-style stem cleaner for odd names
    return domain_from_pdf(pdf) or stem


def process_session(session: str, *, do_images: bool) -> int:
    meta = SESSION_META[session]
    sdir = MONK / session
    if not sdir.is_dir():
        print(f"[{session}] missing {sdir}", file=sys.stderr)
        return 0
    pdfs = sorted(sdir.glob("*.pdf"))
    # skip answer sheets if any slipped in
    pdfs = [p for p in pdfs if "정답" not in p.name]
    if not pdfs:
        print(f"[{session}] no PDFs", file=sys.stderr)
        return 0

    items: list[dict] = []
    by_dom: dict[str, int] = {}
    for pdf in pdfs:
        domain = _domain(pdf)
        pairs = split_questions(extract_pdf_text(pdf))
        by_dom[domain] = by_dom.get(domain, 0) + len(pairs)
        slug = re.sub(r"[^0-9A-Za-z가-힣]+", "_", domain)[:40]
        for qnum, body in pairs:
            items.append({
                "id": f"{meta['source']}_{slug}_q{qnum:02d}",
                "text": body[:12000],
                "gold": "CSAT",
                "source": meta["source"],
                "group": meta["group"],
                "domain": domain,
                "qnum": qnum,
                "kind": meta["kind"],
                "session": session,
                "pdf": str(pdf.resolve().relative_to(ROOT).as_posix()),
            })

    out = sdir / "items.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(
        f"[{session}] {meta['label']}  pdfs={len(pdfs)}  "
        f"questions={len(items)}  pool={meta['pool']}",
        file=sys.stderr,
    )
    for d, n in sorted(by_dom.items(), key=lambda x: (-x[1], x[0]))[:12]:
        print(f"  {n:>3}  {d}", file=sys.stderr)
    if len(by_dom) > 12:
        print(f"  … {len(by_dom) - 12} more domains", file=sys.stderr)
    print(f"[{session}] wrote {out}", file=sys.stderr)

    if do_images:
        # render into session/images for optional crops
        render_images(sdir, sdir, max_pages=8)

    return len(items)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default="26-09,26-10")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()
    total = 0
    for s in [x.strip() for x in args.sessions.split(",") if x.strip()]:
        if s not in SESSION_META:
            ap.error(f"unknown session {s}; choose from {list(SESSION_META)}")
        total += process_session(s, do_images=not args.no_images)
    print(f"done. total questions={total}", file=sys.stderr)


if __name__ == "__main__":
    main()
