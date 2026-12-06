"""Build text-only train sample for stacker fit.

v5 — **add** CSAT choice-ablated standins on top of the full core set
(do not replace). Default size **345** = 300 legacy + 45 ablations:

    CSAT 150 (105 core_text + 45 choice_ablate standin)
    NONCSAT 195 (civil 50 · cpa 50 · kmmlu_acct 30 · kmmlu_other 25
                 · geomjeonggosi 30 · casual 10)

Real CSAT image OCR usable under holdout rules is currently **0** in
``train_pool`` / free ``holdout_remainder`` (stubs ~20 chars only), so
ablation is the standin source. Ablation ≈ ``no_choice`` axis only — not
PUA/crop noise.

    python train/make_train_sample_300.py
    python train/make_train_sample_300.py --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.qnum import ablate_choice_lines, parse_question_number  # noqa: E402
from train.doc_group import assign_doc_group  # noqa: E402
from train.make_frozen_eval import _slot_of, subject_canon  # noqa: E402

POOL = ROOT / "data" / "train_pool.jsonl"
FROZEN = ROOT / "data" / "frozen_eval.jsonl"
OUT = ROOT / "data" / "train_sample_300.jsonl"  # filename kept; n=345
MANIFEST = ROOT / "data" / "TRAIN_SAMPLE_300.md"
VERSION = "v5_add_ablate_345"
MIN_OCR = 40
MIN_ABLATE = 40
SEED = 0

# Core quotas (legacy 300) + ablations added on top.
CSAT_CORE_N = 105
CSAT_ABLATE_N = 45  # ADDITIVE — not taken from core
TARGETS_NON: dict[str, int] = {
    "civil_ko_en": 50,
    "cpa_exam": 50,
    "kmmlu_acct": 30,
    "kmmlu_other": 25,
    "geomjeonggosi": 30,
    "casual_qa": 10,
}
EXPECTED_N = CSAT_CORE_N + CSAT_ABLATE_N + sum(TARGETS_NON.values())  # 345

YEAR_HOLDOUT_SOURCES = {
    "kice_2021", "kice_2021_image",
    "kice_2025", "kice_2025_image",
    "csat_synthetic",
}
SESSION_HOLDOUT_PREFIXES = ("hakpyeong", "mopyeong")


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _is_image(row: dict) -> bool:
    return (row.get("type") or "").lower() == "image" or bool(
        row.get("image_path") or row.get("image_path_rel")
    )


def _ocr_text(row: dict) -> str:
    return (row.get("text") or row.get("ocr_text") or "").strip()


def _as_only_txt(row: dict, *, role: str, text: str | None = None) -> dict:
    out = dict(row)
    out["train_sample_version"] = VERSION
    out["only_txt_role"] = role
    out["orig_type"] = "image" if _is_image(row) else (row.get("type") or "text")
    out["type"] = "text"
    out["subject_canon"] = subject_canon(out)
    if text is not None:
        out["text"] = text
    elif role == "image_ocr_standin":
        out["text"] = _ocr_text(row)
    return out


def _source_blocked(row: dict) -> bool:
    src = str(row.get("source") or "")
    if src.startswith("saningong"):
        return True
    if src in YEAR_HOLDOUT_SOURCES or _slot_of(row) == "csat_synthetic":
        return True
    if any(src.startswith(p) or p in src for p in SESSION_HOLDOUT_PREFIXES):
        return True
    return False


def _usable_text(row: dict) -> bool:
    if _is_image(row):
        return len(_ocr_text(row)) >= MIN_OCR
    text = (row.get("text") or "").strip()
    if not text:
        return False
    if _slot_of(row) == "casual_qa":
        return True
    return len(text) >= 40


def _collect_candidates(
    frozen_ids: set[str],
    frozen_dgs: set[str],
) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    seen: set[str] = set()
    slots_wanted = {"csat_kice", *TARGETS_NON}

    def _add(row: dict) -> None:
        rid = str(row.get("id") or "")
        if not rid or rid in frozen_ids or rid in seen:
            return
        assign_doc_group(row)
        if row.get("doc_group") in frozen_dgs:
            return
        if _source_blocked(row):
            return
        if not _usable_text(row):
            return
        slot = _slot_of(row)
        if slot is None or slot not in slots_wanted:
            return
        buckets[slot].append(row)
        seen.add(rid)

    for r in _load(POOL):
        _add(r)

    try:
        from train.build_dataset import fetch_geomjeonggosi_year
        for year in ("2025", "2026"):
            for r in fetch_geomjeonggosi_year(year):
                _add(r)
    except Exception as exc:
        print(f"[train_sample] geomjeonggosi top-up skip: {exc}", file=sys.stderr)

    for slot, rows in buckets.items():
        print(f"[train_sample] candidates {slot}={len(rows)}", file=sys.stderr)
    return buckets


def _ablate_priority(row: dict) -> tuple[int, int, int]:
    text = row.get("text") or ""
    qn = parse_question_number(text)
    ablated = ablate_choice_lines(text)
    lost = max(0, len(text) - len(ablated))
    in_sa = 0 if (qn and 22 <= qn <= 30) else 1
    return (in_sa, -lost, -(qn or 0))


def build(seed: int = SEED) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    frozen = _load(FROZEN)
    if not frozen:
        raise SystemExit(f"missing {FROZEN}")
    frozen_ids = {r["id"] for r in frozen}
    frozen_dgs = {r.get("doc_group") for r in frozen if r.get("doc_group")}

    buckets = _collect_candidates(frozen_ids, frozen_dgs)
    for slot in buckets:
        rng.shuffle(buckets[slot])

    picked: list[dict] = []
    fill: dict[str, int] = {}
    gaps: dict[str, int] = {}
    used_fps: set[str] = set()
    used_ids: set[str] = set()

    # --- CSAT core 105 (keep full set; do NOT shrink for ablations) ---
    csat_text = [r for r in buckets.get("csat_kice", []) if not _is_image(r)]
    core_take: list[dict] = []
    for r in csat_text:
        if len(core_take) >= CSAT_CORE_N:
            break
        rid = str(r.get("id") or "")
        fp = str(r.get("text_fp") or rid)
        if rid in used_ids or fp in used_fps:
            continue
        row = _as_only_txt(r, role="core_text")
        row["train_slot"] = "csat_kice"
        row["frozen_slot"] = "csat_kice"
        core_take.append(row)
        used_ids.add(rid)
        used_fps.add(fp)
    if len(core_take) < CSAT_CORE_N:
        gaps["csat_kice_core"] = CSAT_CORE_N - len(core_take)
    fill["csat_kice_core"] = len(core_take)
    picked.extend(core_take)

    # --- ADD 45 choice-ablated standins from unused CSAT texts ---
    ablate_pool = [r for r in csat_text if str(r.get("id") or "") not in used_ids]
    ablate_pool.sort(key=_ablate_priority)
    standin_take: list[dict] = []
    for r in ablate_pool:
        if len(standin_take) >= CSAT_ABLATE_N:
            break
        text = r.get("text") or ""
        ablated = ablate_choice_lines(text)
        if len(ablated) < MIN_ABLATE or ablated == text.strip():
            continue
        rid = str(r.get("id") or "")
        fp = str(r.get("text_fp") or rid)
        if rid in used_ids or fp in used_fps:
            continue
        row = _as_only_txt(r, role="image_ocr_standin", text=ablated)
        row["train_slot"] = "csat_kice"
        row["frozen_slot"] = "csat_kice"
        row["standin_kind"] = "choice_ablate"
        row["id"] = f"{rid}__ablate"
        standin_take.append(row)
        used_ids.add(rid)
        used_fps.add(fp)
    if len(standin_take) < CSAT_ABLATE_N:
        gaps["csat_ablate"] = CSAT_ABLATE_N - len(standin_take)
    fill["csat_ablate"] = len(standin_take)
    fill["csat_kice"] = len(core_take) + len(standin_take)
    picked.extend(standin_take)

    # --- NONCSAT slots (legacy 195) ---
    for slot, target in TARGETS_NON.items():
        cand = buckets.get(slot, [])
        texts = [r for r in cand if not _is_image(r)]
        imgs = [r for r in cand if _is_image(r)]
        ordered = texts + imgs
        take: list[dict] = []
        for r in ordered:
            if len(take) >= target:
                break
            rid = str(r.get("id") or "")
            fp = str(r.get("text_fp") or rid)
            if rid in used_ids or fp in used_fps:
                continue
            if r.get("doc_group") in frozen_dgs:
                continue
            take.append(r)
            used_ids.add(rid)
            used_fps.add(fp)
        if len(take) < target:
            gaps[slot] = target - len(take)
        for r in take:
            role = "image_ocr_standin" if _is_image(r) else "core_text"
            row = _as_only_txt(r, role=role)
            row["train_slot"] = slot
            row["frozen_slot"] = slot
            picked.append(row)
        fill[slot] = len(take)

    picked.sort(key=lambda r: (r.get("train_slot") or "", r["id"]))

    meta = {
        "version": VERSION,
        "seed": seed,
        "n": len(picked),
        "expected_n": EXPECTED_N,
        "csat_core": len(core_take),
        "csat_ablate": len(standin_take),
        "filled": fill,
        "gaps": gaps,
        "gold": dict(Counter(r["gold"] for r in picked)),
        "roles": dict(Counter(r["only_txt_role"] for r in picked)),
        "note": "ablation additive; real CSAT image OCR usable under holdout=0",
    }
    return picked, meta


def verify(rows: list[dict], meta: dict | None = None) -> None:
    assert len(rows) == EXPECTED_N, (len(rows), EXPECTED_N)
    assert all((r.get("type") or "text") == "text" for r in rows)
    assert not any(str(r.get("source") or "").startswith("saningong") for r in rows)
    assert not any("hakpyeong" in str(r.get("source") or "") for r in rows)
    assert not any("mopyeong" in str(r.get("source") or "") for r in rows)

    frozen = _load(FROZEN)
    frozen_ids = {r["id"] for r in frozen}
    frozen_dgs = {r.get("doc_group") for r in frozen if r.get("doc_group")}
    for r in rows:
        base = str(r["id"]).removesuffix("__ablate")
        assert base not in frozen_ids
        assert r.get("doc_group") not in frozen_dgs

    gold = Counter(r["gold"] for r in rows)
    assert gold["CSAT"] == CSAT_CORE_N + CSAT_ABLATE_N, gold
    assert gold["NONCSAT"] == sum(TARGETS_NON.values()), gold

    roles = Counter(r.get("only_txt_role") for r in rows)
    ablate = sum(1 for r in rows if r.get("standin_kind") == "choice_ablate")
    assert ablate == CSAT_ABLATE_N, ablate
    assert roles.get("image_ocr_standin", 0) >= CSAT_ABLATE_N, roles
    # core CSAT not shrunk
    core_csat = sum(
        1 for r in rows
        if r.get("train_slot") == "csat_kice" and r.get("only_txt_role") == "core_text"
    )
    assert core_csat == CSAT_CORE_N, core_csat

    print(
        f"[verify] OK n={len(rows)} gold={dict(gold)} "
        f"core_csat={core_csat} ablate={ablate}",
        file=sys.stderr,
    )


def _write_manifest(meta: dict, digest: str) -> None:
    lines = [
        f"# TRAIN_SAMPLE ({meta['version']})",
        "",
        f"n=**{meta['n']}** (legacy 300 **+** {meta['csat_ablate']} CSAT choice-ablate standins).",
        f"Gold: `{meta['gold']}` → CSAT ratio improved vs 105/300.",
        "",
        f"- file: `data/train_sample_300.jsonl`",
        f"- SHA256: `{digest}`",
        f"- CSAT core: **{meta['csat_core']}** · ablate added: **{meta['csat_ablate']}**",
        f"- rebuild: `python train/make_train_sample_300.py`",
        "",
        "## Why ablation (not real OCR standin)",
        "",
        "- `train_pool` CSAT images: 12, all stub OCR (~20 chars).",
        "- `holdout_remainder` free-doc_group usable OCR CSAT: **0**.",
        "- Ablation teaches `fmt=없음` can still be CSAT (`no_choice` axis only).",
        "",
        "## Next (server)",
        "",
        "```bash",
        "cp .factchat_cache/extracts_train_sample_300_v3.jsonl \\",
        "   .factchat_cache/extracts_train_sample_300_v5.jsonl",
        "python eval/cache_extracts.py --mode real \\",
        "  --devset data/train_sample_300.jsonl \\",
        "  --out .factchat_cache/extracts_train_sample_300_v5.jsonl \\",
        "  --max_calls 80 --max_usd 0.05",
        "python eval/fit_eval_stacker_cached.py \\",
        "  --train-items data/train_sample_300.jsonl \\",
        "  --train-cache .factchat_cache/extracts_train_sample_300_v5.jsonl \\",
        "  --eval-items data/frozen_only_txt.jsonl \\",
        "  --eval-cache .factchat_cache/extracts_frozen_only_txt_v13.jsonl \\",
        "  --out models/stacker.joblib --out-pred models/stacker.pred.csv",
        "python eval/analyze_stacker_pred.py",
        "```",
        "",
    ]
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    if args.verify:
        rows = _load(args.out)
        if not rows:
            raise SystemExit(f"missing {args.out}")
        verify(rows)
        print(_sha(args.out))
        return

    rows, meta = build(seed=args.seed)
    verify(rows, meta)
    if len(rows) != EXPECTED_N:
        raise SystemExit(f"expected {EXPECTED_N}, got {len(rows)}; gaps={meta['gaps']}")
    _write(args.out, rows)
    digest = _sha(args.out)
    _write_manifest(meta, digest)
    print(f"[wrote] {args.out} n={len(rows)} SHA256={digest}", file=sys.stderr)
    print(digest)


if __name__ == "__main__":
    main()
