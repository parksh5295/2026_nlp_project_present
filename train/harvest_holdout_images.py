#!/usr/bin/env python3
"""Harvest holdout item-crop images from sources OUTSIDE frozen / pool / train.

Writes ONLY these new paths (never touches pool.jsonl, pool_images/,
frozen_eval*, train_pool.jsonl):
  data/holdout_raw/                  extracted PDFs from zips (new dir)
  data/holdout_images/               new item crops
  data/holdout_images.jsonl          new manifest (rows have NO text / ocr_text)
  data/holdout_images_manifest.json  counts + exclusions + sha256

Sources
  CSAT   : data/csat/2027/pdfs            -> kice_2027_image (gold CSAT)
  NONCSAT (label table explicit): cpa2023, 세무사 2023-2026, 공무원 2024-2026, ncs
                                  (NCS added to docs/LABEL_BOUNDARY.md on 2026-12-03)
Excluded: 검정고시 (AMBIGUOUS), saningong (216/226 ids overlap train text),
          leet 2023 (scanned, no text layer), leet 2026 (hwp only),
          any doc_group already in frozen/pool/train.

Usage:
  python train/harvest_holdout_images.py --dry-run
  python train/harvest_holdout_images.py            # refuses if outputs exist
  python train/harvest_holdout_images.py --force    # overwrite the NEW holdout outputs only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402

import train.build_pool_images as bp  # noqa: E402  (helpers only; no main())
from csatgate.paths import to_repo_rel  # noqa: E402
from train.doc_group import assign_doc_group  # noqa: E402

RAW_DIR = ROOT / "data" / "holdout_raw"
OUT_DIR = ROOT / "data" / "holdout_images"
OUT_JSONL = ROOT / "data" / "holdout_images.jsonl"
MANIFEST = ROOT / "data" / "holdout_images_manifest.json"

PROTECTED = [
    ROOT / "data" / "pool.jsonl",
    ROOT / "data" / "pool_images",
    ROOT / "data" / "frozen_eval.jsonl",
    ROOT / "data" / "frozen_eval_images",
    ROOT / "data" / "train_pool.jsonl",
]
EXISTING_DOC_SOURCES = [
    ROOT / "data" / "frozen_eval.jsonl",
    ROOT / "data" / "pool.jsonl",
    ROOT / "data" / "train_pool.jsonl",
]

SEED = 20261203
CSAT_QUOTA = 60
NONCSAT_QUOTA = {"cpa": 10, "sewmusa": 15, "gongmu": 26, "ncs": 10}
MAX_PER_DOC = 3
MAX_CANDS_PER_PDF = 60
SKIP_NAME = re.compile(r"정답|해설|가답안|답안|answer", re.I)
PENDING_GROUPS: set[str] = set()  # empty since 2026-12-03 (NCS labelled NONCSAT)


def _fix_zip_name(info: zipfile.ZipInfo) -> str:
    """Windows zips without UTF-8 flag: cp437-mangled bytes are really cp949."""
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("cp949")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


def extract_pdfs(zpath: Path, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = _fix_zip_name(info)
            if not name.lower().endswith(".pdf") or SKIP_NAME.search(name):
                continue
            target = dest / Path(name).name
            if not target.exists():
                with z.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            out.append(target)
    return out


def build_sources() -> list[dict]:
    """Return [{pdf, source, group, gold, label_status}] for every candidate PDF."""
    items: list[dict] = []

    for pdf in sorted((ROOT / "data" / "csat" / "2027" / "pdfs").glob("*.pdf")):
        if SKIP_NAME.search(pdf.name):
            continue
        items.append(dict(pdf=pdf, source="kice_2027_image", group="kice", gold="CSAT",
                          label_status="ok"))

    for pdf in sorted((ROOT / "data" / "cpa").glob("*(2023-2).pdf")):
        items.append(dict(pdf=pdf, source="cpa2023_image", group="cpa", gold="NONCSAT",
                          label_status="ok"))

    for zpath in sorted((ROOT / "data" / "세무사").glob("*.zip")):
        year = re.search(r"(20\d{2})", zpath.name).group(1)
        for pdf in extract_pdfs(zpath, RAW_DIR / "sewmusa" / zpath.stem):
            items.append(dict(pdf=pdf, source=f"sewmusa_{year}_image", group="sewmusa",
                              gold="NONCSAT", label_status="ok"))

    for zpath in sorted((ROOT / "data" / "gongmu").glob("*.zip")):
        year = zpath.stem
        for pdf in extract_pdfs(zpath, RAW_DIR / "gongmu" / year):
            items.append(dict(pdf=pdf, source=f"gongmu_{year}_image", group="gongmu",
                              gold="NONCSAT", label_status="ok"))

    for pdf in sorted((ROOT / "data" / "ncs").glob("*.pdf")):
        items.append(dict(pdf=pdf, source="ncs_2024_image", group="ncs", gold="NONCSAT",
                          label_status="ok"))

    # LEET 2023 추리논증 PDFs have no text layer (scanned) -> no item bands -> skipped.
    return items


def doc_domain(pdf: Path, group: str) -> str:
    if group == "kice":
        return bp._domain_from_pdf(pdf)
    stem = re.sub(r"\((짝수|홀수)형\)", "", pdf.stem).strip()
    return stem[:60]


def existing_doc_groups() -> set[str]:
    keys: set[str] = set()
    for path in EXISTING_DOC_SOURCES:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                dg = json.loads(line).get("doc_group")
                if dg:
                    keys.add(str(dg))
    return keys


def probe_doc_group(item: dict) -> str:
    row = {
        "id": "probe",
        "source": item["source"],
        "domain": doc_domain(item["pdf"], item["group"]),
        "note": f"from {item['pdf'].name}",
        "text": "",
    }
    assign_doc_group(row)  # mutates row["doc_group"]
    return str(row["doc_group"])


def _clip_ok(text: str) -> bool:
    if len(text) < 40:
        return False
    if re.search(r"[①②③④⑤]", text) or re.search(r"(?m)^\s*[1-5]\s*[\.\)]\s*\S", text):
        return True
    return bool(re.search(r"(값은|것은|고르시오|해당|옳은|적절)", text))


def collect_candidates(item: dict, rng: random.Random) -> list[dict]:
    pdf = item["pdf"]
    cands: list[dict] = []
    try:
        doc = pymupdf.open(pdf)
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] cannot open {pdf.name}: {exc}")
        return cands
    try:
        pages = list(range(doc.page_count))
        rng.shuffle(pages)
        for pi in pages:
            page = doc.load_page(pi)
            for y0, y1, qn in bp._item_bands(page):
                rect = (page.rect.width * 0.04, y0, page.rect.width * 0.96, y1)
                text = (page.get_text("text", clip=pymupdf.Rect(*rect)) or "").strip()
                if not _clip_ok(text):
                    continue
                cands.append({**item, "pi": pi, "qn": qn, "rect": rect})
                if len(cands) >= MAX_CANDS_PER_PDF:
                    return cands
    finally:
        doc.close()
    return cands


def pick_round_robin(cands: list[dict], quota: int, rng: random.Random) -> list[dict]:
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for c in cands:
        by_doc[c["doc_group"]].append(c)
    docs = list(by_doc)
    rng.shuffle(docs)
    for d in docs:
        rng.shuffle(by_doc[d])
    picked: list[dict] = []
    taken: Counter = Counter()
    progress = True
    while len(picked) < quota and progress:
        progress = False
        for d in docs:
            if len(picked) >= quota:
                break
            if taken[d] >= MAX_PER_DOC or not by_doc[d]:
                continue
            picked.append(by_doc[d].pop())
            taken[d] += 1
            progress = True
    return picked


def guard_outputs() -> None:
    for out in (OUT_DIR, OUT_JSONL, MANIFEST):
        for prot in PROTECTED:
            if out == prot or prot in out.parents:
                raise SystemExit(f"refusing: output {out} overlaps protected {prot}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    guard_outputs()
    if not args.dry_run and not args.force and (OUT_DIR.exists() or OUT_JSONL.exists()):
        raise SystemExit("holdout outputs already exist; rerun with --force to replace them")

    rng = random.Random(SEED)
    existing = existing_doc_groups()
    items = build_sources()
    print(f"candidate PDFs: {len(items)}")

    by_family: dict[str, list[dict]] = defaultdict(list)
    dropped_overlap: Counter = Counter()
    for item in items:
        item["doc_group"] = probe_doc_group(item)
        if item["doc_group"] in existing:
            dropped_overlap[item["source"]] += 1
            continue
        by_family[item["group"]].append(item)

    quotas = {"kice": CSAT_QUOTA, **NONCSAT_QUOTA}
    picked_all: list[dict] = []
    report: dict[str, dict] = {}
    for family, quota in quotas.items():
        pdfs = by_family.get(family, [])
        cands: list[dict] = []
        for item in pdfs:
            cands.extend(collect_candidates(item, rng))
        picked = pick_round_robin(cands, quota, rng)
        docs = {c["doc_group"] for c in cands}
        report[family] = {
            "pdfs": len(pdfs), "candidates": len(cands), "docs": len(docs),
            "quota": quota, "picked": len(picked),
            "shortfall": quota - len(picked),
            "label_status": sorted({c["label_status"] for c in pdfs}) or ["-"],
        }
        print(f"  {family:9s} pdfs={len(pdfs):3d} cands={len(cands):4d} docs={len(docs):3d} "
              f"picked={len(picked)}/{quota}")
        picked_all.extend(picked)

    print(f"dropped (doc_group already in frozen/pool/train): {dict(dropped_overlap)}")
    if args.dry_run:
        print("dry-run: no crops written.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    kind_idx: Counter = Counter()
    open_docs: dict[Path, pymupdf.Document] = {}
    try:
        for c in picked_all:
            pdf = c["pdf"]
            if pdf not in open_docs:
                open_docs[pdf] = pymupdf.open(pdf)
            page = open_docs[pdf].load_page(c["pi"])
            kind = "csat" if c["gold"] == "CSAT" else "noncsat"
            idx = kind_idx[kind]
            kind_idx[kind] += 1
            qtag = f"q{c['qn']}" if c["qn"] else "p"
            degrade = idx % 2 == 0
            dest = OUT_DIR / kind / f"holdout_img_{kind}_{idx:04d}_{qtag}.{'jpg' if degrade else 'png'}"
            dest = bp._save_clip(page, pymupdf.Rect(*c["rect"]), dest, rng, degrade=degrade)
            rel = to_repo_rel(dest, root=ROOT)
            domain = doc_domain(pdf, c["group"])
            row = {
                "id": f"holdout_img_{kind}_{idx:04d}",
                "gold": c["gold"],
                "source": c["source"],
                "group": c["group"],
                "label_status": c["label_status"],
                "domain": domain,
                "type": "image",
                "unit": "item",
                "text": f"[ITEM_IMAGE] {pdf.stem[:40]} q{c['qn']}",
                "image_path": rel,
                "image_path_rel": rel,
                "note": f"from {pdf.name} page={c['pi']} q={c['qn']}",
            }
            assign_doc_group(row)
            rows.append(row)
    finally:
        for d in open_docs.values():
            d.close()

    # Post-checks
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    assert len({r["image_path"] for r in rows}) == len(rows), "duplicate image paths"
    assert not (set(r["doc_group"] for r in rows) & existing), "doc_group overlap"
    assert all("ocr_text" not in r for r in rows), "ocr_text leaked"

    OUT_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                         encoding="utf-8")
    sha = hashlib.sha256(OUT_JSONL.read_bytes()).hexdigest()
    manifest = {
        "seed": SEED,
        "rows": len(rows),
        "gold": dict(Counter(r["gold"] for r in rows)),
        "by_source": dict(Counter(r["source"] for r in rows)),
        "docs": len({r["doc_group"] for r in rows}),
        "families": report,
        "dropped_overlap": dict(dropped_overlap),
        "excluded": {
            "검정고시": "AMBIGUOUS in docs/LABEL_BOUNDARY.md",
            "saningong": "216/226 artlSeq overlap train text rows",
            "leet_2023": "scanned PDF, no text layer (no item bands)",
            "leet_2026_언어이해": "hwp only (not parsed)",
        },
        "label_pending_sources": sorted(PENDING_GROUPS),
        "sha256_jsonl": sha,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} rows -> {OUT_JSONL.name}  sha256={sha[:16]}...")
    print(json.dumps(manifest["gold"], ensure_ascii=False), "docs:", manifest["docs"])


if __name__ == "__main__":
    main()
