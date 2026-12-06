"""Document-level group keys for leak-safe splits.

Same exam sheet / license booklet / subject paper must stay entirely on one
side of train vs frozen_eval. Passage-linked 국어·영어 items share the subject
paper key (year + domain), so a passage and its items never cross the split.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

_WS = re.compile(r"\s+")
_BAD = re.compile(r"[^\w가-힣\-]+", re.UNICODE)


def _slug(s: str, n: int = 48) -> str:
    s = _WS.sub("_", (s or "").strip())
    s = _BAD.sub("", s)
    return (s or "unk")[:n]


def text_fingerprint(text: str) -> str:
    """Stable content id (cross text/image modality)."""
    t = _WS.sub(" ", (text or "").strip())[:400]
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]


def assign_doc_group(row: dict[str, Any]) -> str:
    """Return a document-level group key; mutates row['doc_group'] / text_fp."""
    if row.get("doc_group"):
        dg = str(row["doc_group"])
    else:
        src = str(row.get("source") or "unk")
        domain = _slug(str(row.get("domain") or ""))
        note = str(row.get("note") or "")
        # Prefer PDF stem if harvest noted it
        m = re.search(r"from\s+(.+\.pdf)", note, re.I)
        pdf_stem = _slug(m.group(1).removesuffix(".pdf")) if m else ""

        if src.startswith("kice_") or src.startswith("kice") and "_image" in src:
            # kice_2021 / kice_2021_image
            parts = src.replace("_image", "").split("_")
            year = parts[1] if len(parts) > 1 else "unk"
            dg = f"kice_{year}_{domain}"
        elif "mopyeong" in src:
            dg = f"mopyeong_2026_09_{domain or pdf_stem or 'paper'}"
        elif "hakpyeong" in src:
            dg = f"hakpyeong_2026_10_{domain or pdf_stem or 'paper'}"
        elif src.startswith("saningong"):
            # Prefer booklet/PDF identity over coarse "기술자격"
            dg = f"saningong_{pdf_stem or domain or 'license'}"
        elif src == "gongmuwon":
            # HF dump lacks exam session — keep subject, but shard by id bucket
            # so freezing 50 국어 does not ban all 국어 from train.
            shard = str(row.get("id") or "x")
            shard = hashlib.sha1(shard.encode()).hexdigest()[:2]
            dg = f"gongmuwon_{domain}_s{shard}"
        elif src.startswith("kmmlu"):
            dg = f"{src.replace('_image','')}_{domain}"
        elif src == "casual":
            # each casual prompt is its own doc (no shared paper)
            dg = f"casual_{row.get('id') or text_fingerprint(row.get('text') or '')}"
        elif src == "csat_synthetic":
            # each newly written item is its own document (no shared exam sheet)
            dg = f"csat_synth_{row.get('id') or text_fingerprint(row.get('text') or '')}"
        elif src == "kmmlu_cpa":
            dg = f"kmmlu_cpa_{domain}_{row.get('id') or 'x'}"
        elif src.startswith("cpa1") or src.startswith("cpa2") or src == "cpa":
            # one subject paper (year + domain) stays on one side of the split
            year = ""
            m_y = re.search(r"cpa[12]?_?(20\d{2})", src)
            if m_y:
                year = m_y.group(1)
            dg = f"{src.split('_')[0]}_{year or 'y'}_{domain or pdf_stem or 'paper'}"
        else:
            dg = f"{src}_{domain or pdf_stem or row.get('id') or 'x'}"

    row["doc_group"] = dg
    if row.get("text"):
        row["text_fp"] = text_fingerprint(row["text"])
    # Keep coarse CV group for LOSO compatibility
    if not row.get("group"):
        src = str(row.get("source") or "")
        if src.startswith("kice"):
            row["group"] = "kice_csat"
        elif "mopyeong" in src:
            row["group"] = "mopyeong"
        elif "hakpyeong" in src:
            row["group"] = "hakpyeong"
        elif src.startswith("saningong"):
            row["group"] = "saningong"
        else:
            row["group"] = src.replace("_image", "")
    return dg


def annotate_rows(rows: list[dict]) -> list[dict]:
    for r in rows:
        assign_doc_group(r)
    # Merge doc_groups when text_fp collides across modalities (same item)
    fp_to_dg: dict[str, str] = {}
    for r in rows:
        fp = r.get("text_fp")
        if not fp:
            continue
        if fp in fp_to_dg:
            # unify to first-seen doc_group
            r["doc_group"] = fp_to_dg[fp]
        else:
            fp_to_dg[fp] = r["doc_group"]
    return rows
