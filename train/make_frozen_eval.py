"""Build immutable FROZEN_EVAL + TRAIN_POOL from the working pool.

Protocol
--------
pool (annotated)
  ├─ data/frozen_eval.jsonl   # never edit; bump to v2 if needed
  └─ data/train_pool.jsonl    # grow freely

Selection is by *doc_group* (원본 문서: 연도·회차·과목/자격). Same sheet never
splits across frozen and train. text/image siblings share doc_group / text_fp.

Target slots (v13) — CSAT 150 / NONCSAT 150, CSAT origin split.
subject_canon 8값; csat_kice는 과목별 text+image 동시 배분.

산인공(실기 안내문) 슬롯 제거 → 검정고시(객관식)로 대체.
NONCSAT 이미지는 CPA / 검정고시 item crop.

| slot              | target | gold     |
|-------------------|-------:|----------|
| csat_kice         |    100 | CSAT     |
| csat_mopyeong     |     25 | CSAT     |
| csat_synthetic    |     25 | CSAT     |
| geomjeonggosi     |     25 | NONCSAT  |
| kmmlu_acct        |     25 | NONCSAT  |
| kmmlu_other       |     20 | NONCSAT  |
| casual_qa         |     10 | NONCSAT  |
| civil_ko_en       |     35 | NONCSAT  |
| cpa_exam          |     35 | NONCSAT  |

    python train/make_frozen_eval.py --seed 0 --version v13_drop_saningong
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

from csatgate.paths import (  # noqa: E402
    looks_like_windows_abs,
    resolve_image,
    to_repo_rel,
)
from train.doc_group import annotate_rows, assign_doc_group  # noqa: E402

# v13 headline: 300 = CSAT 150 (100+25+25) + NONCSAT 150
TARGETS = {
    "csat_kice": 100,
    "csat_mopyeong": 25,
    "csat_synthetic": 25,
    "geomjeonggosi": 25,
    "kmmlu_acct": 25,
    "kmmlu_other": 20,
    "casual_qa": 10,
    "civil_ko_en": 35,
    "cpa_exam": 35,
}

# Broken PDF-split fragments — never freeze.
EXCLUDE_IDS = {
    "cpa1_2026_회계학_q07",
}

# Canonical subject labels (reporting + quotas). domain stays raw.
SUBJECT_CANON = (
    "국어", "수학", "영어", "한국사", "사탐", "과탐", "제2외국어", "직업탐구",
)

# Subject buckets inside csat_kice (sum → 100). 제2 축소 → 국/수/영 보강.
CSAT_SUBJECT_QUOTAS: dict[str, int] = {
    "국어": 19,
    "수학": 19,
    "영어": 19,
    "한국사": 13,
    "사탐": 9,
    "과탐": 8,
    "제2외국어": 7,
    "직업탐구": 6,
}
# Image targets inside csat_kice (sum → 53). Same doc_group may supply both
# text and image into frozen — modalities are allocated jointly.
CSAT_SUBJECT_IMAGE_TARGETS: dict[str, int] = {
    "국어": 10,
    "수학": 11,
    "영어": 8,    # still majority text (11) for CSAT↔civil boundary
    "한국사": 6,
    "사탐": 6,
    "과탐": 6,
    "제2외국어": 3,
    "직업탐구": 3,
}
# CSAT image floor after kice + mopyeong (NONCSAT images via geom/cpa).
CSAT_IMAGE_FLOOR = 70
MOPYEONG_IMAGE_TARGET = 15
NONCSAT_IMAGE_FLOOR = 25


def subject_canon(row: dict) -> str:
    """Normalize domain/PDF stem noise into one of SUBJECT_CANON (+기타)."""
    iid = str(row.get("id") or "")
    note = str(row.get("note") or "")
    src = str(row.get("source") or "")
    domain = str(row.get("domain") or "")
    blob = f"{iid} {note} {src} {domain}"
    # Order: 중국어 before 국어 (substring trap).
    if any(
        k in blob
        for k in (
            "일본어", "외_일", "독일어", "외_독", "중국어", "외_중", "베트남",
            "한문", "프랑스", "스페인", "러시아", "외_노", "아랍", "외_아",
            "제2",
        )
    ):
        return "제2외국어"
    if any(k in blob for k in ("직업", "직탐", "농업", "공업", "상업", "해양", "가정",
                                 "인간_발달", "성공적인", "직업생활")):
        return "직업탐구"
    if any(k in blob for k in ("물리", "화학", "생명", "지구", "과탐")):
        return "과탐"
    if any(
        k in blob
        for k in (
            "생활과", "윤리", "한국지리", "세계지리", "동아시아", "세계사",
            "경제", "정치", "사회문화", "사회·문화", "사탐", "법과",
        )
    ):
        return "사탐"
    if "한국사" in blob or "국사" in blob:
        return "한국사"
    if any(k in blob for k in ("수학", "나형", "가형", "미적분", "기하", "확률")):
        return "수학"
    if "영어" in blob:
        return "영어"
    if "국어" in blob or "화법" in blob or "언매" in blob or "언어와매체" in blob:
        return "국어"
    if "synth" in src or "synthetic" in src:
        text = str(row.get("text") or "")
        if any(k in text for k in ("확률", "함수", "적분", "방정식", "이차")):
            return "수학"
        if any(k in text for k in ("다음 글", "빈칸", "요지", "주장")):
            return "영어"
        return "영어"
    return "기타"


def _csat_subject_bucket(row: dict) -> str:
    """Alias used by pickers — same as subject_canon."""
    return subject_canon(row)

# frozen 전용 소스: train에서 완전히 제외 (연도 단위 분리)
FROZEN_ONLY_SOURCES = {
    "kice_2021", "kice_2021_image",
    "kice_2025", "kice_2025_image",
    "mopyeong_2026_09", "mopyeong_2026_09_image",
    "csat_synthetic",
}


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _slot_of(row: dict) -> str | None:
    src = str(row.get("source") or "")
    domain = str(row.get("domain") or "")
    gold = row.get("gold")

    if src == "csat_synthetic" or row.get("slot") == "csat_synthetic":
        return "csat_synthetic"
    if gold == "CSAT" and ("mopyeong" in src or "hakpyeong" in src):
        return "csat_mopyeong"
    if gold == "CSAT" and (src.startswith("kice") or src.startswith("csat20")):
        return "csat_kice"
    # 산인공 실기 공개문제는 frozen 슬롯에서 제외 (학습 pool에만 남을 수 있음).
    if src.startswith("saningong"):
        return None
    if src.startswith("geomjeonggosi"):
        return "geomjeonggosi"
    if (
        src.startswith("cpa1")
        or src.startswith("cpa2")
        or src in ("cpa", "cpa1_image", "cpa2_image")
    ):
        return "cpa_exam"
    if src == "kmmlu_cpa" or (
        src.startswith("kmmlu")
        and any(k in domain for k in ("Accounting", "Taxation", "회계", "세무"))
    ):
        return "kmmlu_acct"
    if src.startswith("kmmlu"):
        return "kmmlu_other"
    if src == "gongmuwon" and any(k in domain for k in ("국어", "영어")):
        return "civil_ko_en"
    if src in ("toeic", "toefl", "eng_cert") or row.get("slot") == "eng_cert":
        return "eng_cert"
    if row.get("slot") == "school_boundary" or src in (
        "school_boundary", "middle_high_boundary",
    ):
        return "school_boundary"
    if src == "casual" or row.get("slot") == "casual_qa":
        return "casual_qa"
    return None


def _ensure_civil_and_casual(pool: list[dict], rng: random.Random) -> list[dict]:
    """Top up 공무원 국어/영어 + casual + 검정고시 into the working pool."""
    have_ids = {r["id"] for r in pool}
    # casual seeds
    casual_path = ROOT / "train" / "seeds" / "casual.jsonl"
    if casual_path.is_file():
        from train.build_dataset import fetch_casual
        for r in fetch_casual():
            if r["id"] in have_ids:
                continue
            r["slot"] = "casual_qa"
            assign_doc_group(r)
            pool.append(r)
            have_ids.add(r["id"])

    # gongmuwon 국어/영어 beyond capped pool
    try:
        from train.build_dataset import fetch_gongmuwon
        all_g = fetch_gongmuwon()
    except Exception as exc:
        print(f"[frozen] gongmuwon top-up skipped: {exc}", file=sys.stderr)
        all_g = []
    ko_en = [
        r for r in all_g
        if r.get("domain") in ("국어", "영어") and r["id"] not in have_ids
    ]
    rng.shuffle(ko_en)
    # keep headroom for frozen 50 + some train leftovers
    for r in ko_en[:180]:
        r["slot"] = "civil_ko_en"
        assign_doc_group(r)
        pool.append(r)
        have_ids.add(r["id"])

    # 고졸 검정고시 (객관식) — 산인공 실기 대체 NONCSAT
    try:
        from train.build_dataset import fetch_geomjeonggosi_year
        ged_rows: list[dict] = []
        for year in ("2025", "2026"):
            try:
                ged_rows.extend(fetch_geomjeonggosi_year(year))
            except Exception as exc:
                print(f"[frozen] geomjeonggosi_{year} skip: {exc}", file=sys.stderr)
        rng.shuffle(ged_rows)
        n_add = 0
        for r in ged_rows:
            if r["id"] in have_ids:
                continue
            assign_doc_group(r)
            pool.append(r)
            have_ids.add(r["id"])
            n_add += 1
            if n_add >= 400:
                break
        print(f"[frozen] geomjeonggosi top-up +{n_add}", file=sys.stderr)
    except Exception as exc:
        print(f"[frozen] geomjeonggosi top-up skipped: {exc}", file=sys.stderr)
    return pool


def _pick_by_doc_group(
    candidates: list[dict],
    target: int,
    rng: random.Random,
    *,
    prefer_small: bool = True,
) -> tuple[list[dict], set[str]]:
    """Greedy: take *whole* doc_groups until ≈ target items.

    Never split a doc_group across train/frozen. Prefer smaller groups so we
    get diversity instead of one mega-PDF.
    """
    by_dg: dict[str, list[dict]] = defaultdict(list)
    for r in candidates:
        by_dg[r["doc_group"]].append(r)

    dgs = list(by_dg.keys())
    rng.shuffle(dgs)
    if prefer_small:
        dgs.sort(key=lambda g: (len(by_dg[g]), rng.random()))

    picked: list[dict] = []
    used: set[str] = set()
    for dg in dgs:
        if len(picked) >= target:
            break
        chunk = list(by_dg[dg])
        # If one group would overshoot, subsample by text_fp but keep all
        # modalities of each kept fingerprint (no text/image split).
        if len(picked) + len(chunk) > target and len(chunk) > 1:
            fps = list({r.get("text_fp") or r["id"] for r in chunk})
            rng.shuffle(fps)
            need = max(1, target - len(picked))
            keep_fp = set(fps[:need])
            chunk = [r for r in chunk if (r.get("text_fp") or r["id"]) in keep_fp]
            if not chunk:
                continue
        picked.extend(chunk)
        used.add(dg)
        if len(picked) >= target:
            break
    return picked, used


def _pick_items_diverse(
    candidates: list[dict],
    n: int,
    rng: random.Random,
    *,
    exclude_ids: set[str],
) -> list[dict]:
    """Round-robin across doc_groups — item-level, modality-agnostic.

    Same doc_group may contribute to both text and image quotas inside frozen;
    only ``exclude_ids`` blocks duplicates. Train/frozen holdout still uses the
    union of doc_groups touched by frozen.
    """
    if n <= 0:
        return []
    by_dg: dict[str, list[dict]] = defaultdict(list)
    for r in candidates:
        rid = str(r.get("id") or "")
        if not rid or rid in exclude_ids:
            continue
        by_dg[str(r.get("doc_group") or rid)].append(r)
    for dg in by_dg:
        rng.shuffle(by_dg[dg])
    dgs = list(by_dg.keys())
    rng.shuffle(dgs)
    out: list[dict] = []
    while len(out) < n and dgs:
        progressed = False
        nxt: list[str] = []
        for dg in dgs:
            if len(out) >= n:
                nxt.append(dg)
                continue
            bucket = by_dg[dg]
            if not bucket:
                continue
            out.append(bucket.pop())
            progressed = True
            if bucket:
                nxt.append(dg)
        dgs = nxt
        if not progressed:
            break
    return out


def _normalize_frozen_images(rows: list[dict], rng: random.Random) -> list[dict]:
    """Rewrite frozen image files with phone_aug onto a shared canvas."""
    from train.phone_aug import phone_normalize

    out_dir = ROOT / "data" / "frozen_eval_images"
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed: list[dict] = []
    for i, r in enumerate(rows):
        r = dict(r)
        if (r.get("type") or "text") != "image":
            fixed.append(r)
            continue
        src = resolve_image(r, root=ROOT)
        if src is None:
            # drop broken image row from frozen
            continue
        dest = out_dir / f"frozen_{i:04d}_{r['id'][:40]}.jpg"
        try:
            dest = phone_normalize(src, dest, rng)
        except Exception as exc:
            print(f"[frozen] phone_aug skip {r['id']}: {exc}", file=sys.stderr)
            continue
        # Always store repo-relative POSIX paths (never host absolute).
        rel = to_repo_rel(dest, root=ROOT)
        r["image_path"] = rel
        r["image_path_rel"] = rel
        r["image_aug"] = "phone_normalize_v3"
        # frozen keeps clip OCR as `text` for content voters; train uses stub
        if r.get("ocr_text") and str(r.get("text") or "").startswith("[ITEM_IMAGE]"):
            r["text"] = r["ocr_text"]
        fixed.append(r)
    return fixed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(ROOT / "data" / "pool.jsonl"))
    ap.add_argument("--version", default="v13_drop_saningong")
    ap.add_argument(
        "--strict-verify", action="store_true", default=True,
        help="fail if measured frozen mix misses floors (default on)",
    )
    ap.add_argument(
        "--no-strict-verify", action="store_false", dest="strict_verify",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)

    pool = _load_jsonl(Path(args.pool))
    if not pool:
        raise SystemExit(f"empty pool: {args.pool}")

    pool = _ensure_civil_and_casual(pool, rng)
    annotate_rows(pool)

    # bucket by slot
    buckets: dict[str, list[dict]] = defaultdict(list)
    unscoped: list[dict] = []
    for r in pool:
        if r.get("id") in EXCLUDE_IDS:
            continue
        slot = _slot_of(r)
        # Drop table-tail fragments (<40 chars) — except casual_qa (short by design).
        t = (r.get("text") or r.get("ocr_text") or "").strip()
        if (
            slot != "casual_qa"
            and (r.get("type") or "text") != "image"
            and len(t) < 40
        ):
            continue
        if slot:
            buckets[slot].append(r)
        else:
            unscoped.append(r)

    frozen: list[dict] = []
    frozen_dgs: set[str] = set()
    slot_counts: dict[str, int] = {}
    gaps: dict[str, int] = {}

    def _origin_of(row: dict) -> str:
        src = str(row.get("source") or "")
        if "synth" in src:
            return "synthetic"
        if "mopyeong" in src or "hakpyeong" in src:
            return "mopyeong"
        if src.startswith("kice") or src.startswith("csat20"):
            return "kice"
        return src or "unknown"

    def _commit(slot: str, picked: list[dict], used: set[str], target: int) -> None:
        nonlocal frozen, frozen_dgs
        for r in picked:
            r = dict(r)
            r["frozen_slot"] = slot
            r["frozen_version"] = args.version
            r["origin"] = _origin_of(r)
            r["subject_canon"] = subject_canon(r)
            frozen.append(r)
        frozen_dgs |= used
        slot_counts[slot] = len(picked)
        gaps[slot] = max(0, target - len(picked))
        n_img = sum(1 for r in picked if (r.get("type") or "text") == "image")
        print(
            f"[frozen] {slot}: {len(picked)}/{target}  (gap={gaps[slot]}) "
            f"doc_groups={len(used)} images={n_img}",
            file=sys.stderr,
        )

    def _pick_csat_subjects(
        cands: list[dict],
        target: int,
        quotas: dict[str, int],
        image_targets: dict[str, int],
    ) -> tuple[list[dict], set[str]]:
        """Allocate text+image quotas jointly per subject.

        v11 bug: picking text via whole-doc_group first banned the same paper's
        images. Here both modalities draw item-level from shared doc_groups.
        """
        by_subj: dict[str, list[dict]] = defaultdict(list)
        for r in cands:
            by_subj[subject_canon(r)].append(r)

        picked_all: list[dict] = []
        seen_ids: set[str] = set()

        def _pick_subject(name: str, need: int, *, want_images: int = 0) -> None:
            nonlocal picked_all, seen_ids
            if need <= 0:
                return
            part = by_subj.get(name, [])
            imgs = [r for r in part if (r.get("type") or "text") == "image"]
            texts = [r for r in part if (r.get("type") or "text") != "image"]
            img_need = min(max(0, want_images), need)
            txt_need = need - img_need

            taken_img = _pick_items_diverse(
                imgs, img_need, rng, exclude_ids=seen_ids,
            )
            for r in taken_img:
                seen_ids.add(str(r["id"]))
            taken_txt = _pick_items_diverse(
                texts, txt_need, rng, exclude_ids=seen_ids,
            )
            for r in taken_txt:
                seen_ids.add(str(r["id"]))
            taken = taken_img + taken_txt

            # Fill shortfall from either modality (still item-diverse).
            if len(taken) < need:
                more = _pick_items_diverse(
                    part, need - len(taken), rng, exclude_ids=seen_ids,
                )
                for r in more:
                    seen_ids.add(str(r["id"]))
                taken.extend(more)

            picked_all.extend(taken)
            n_img = sum(1 for r in taken if (r.get("type") or "text") == "image")
            print(
                f"[frozen]   subject {name}: +{len(taken)} "
                f"(want {need}, images {n_img}/{img_need}, "
                f"text {len(taken) - n_img}/{txt_need}, pool {len(part)})",
                file=sys.stderr,
            )

        for subj, q in quotas.items():
            have = sum(1 for r in picked_all if subject_canon(r) == subj)
            _pick_subject(
                subj,
                max(0, q - have),
                want_images=image_targets.get(subj, 0),
            )

        if len(picked_all) < target:
            short = target - len(picked_all)
            order = list(quotas.keys()) + ["기타"]
            for subj in order:
                if short <= 0:
                    break
                before = len(picked_all)
                _pick_subject(subj, short, want_images=0)
                short -= len(picked_all) - before

        if len(picked_all) < target:
            more = _pick_items_diverse(
                cands, target - len(picked_all), rng, exclude_ids=seen_ids,
            )
            picked_all.extend(more)

        if len(picked_all) > target:
            by_s: dict[str, list[dict]] = defaultdict(list)
            for r in picked_all:
                by_s[subject_canon(r)].append(r)
            kept: list[dict] = []
            for subj, q in quotas.items():
                chunk = by_s.pop(subj, [])
                imgs = [r for r in chunk if (r.get("type") or "text") == "image"]
                texts = [r for r in chunk if (r.get("type") or "text") != "image"]
                keep_img = min(len(imgs), image_targets.get(subj, 0), q)
                part = imgs[:keep_img] + texts
                kept.extend(part[:q])
            leftover = [r for chunk in by_s.values() for r in chunk]
            rng.shuffle(leftover)
            have_ids = {str(x["id"]) for x in kept}
            for r in leftover:
                if len(kept) >= target:
                    break
                if str(r["id"]) not in have_ids:
                    kept.append(r)
            picked_all = kept[:target]

        used_all = {r["doc_group"] for r in picked_all}
        sub_counts = Counter(subject_canon(r) for r in picked_all)
        img_counts = Counter(
            subject_canon(r) for r in picked_all
            if (r.get("type") or "text") == "image"
        )
        print(f"[frozen] csat subject mix: {dict(sub_counts)}", file=sys.stderr)
        print(f"[frozen] csat image mix: {dict(img_counts)}", file=sys.stderr)
        return picked_all, used_all

    for slot, target in TARGETS.items():
        cands = [r for r in buckets.get(slot, []) if r["doc_group"] not in frozen_dgs]

        if slot == "csat_kice":
            picked_all, used_all = _pick_csat_subjects(
                cands, target, CSAT_SUBJECT_QUOTAS, CSAT_SUBJECT_IMAGE_TARGETS,
            )
            _commit(slot, picked_all, used_all, target)
            continue

        if slot == "csat_mopyeong":
            # Joint text+image; de-prioritize 제2 (already capped in kice).
            primary = [r for r in cands if subject_canon(r) != "제2외국어"]
            imgs = [r for r in primary if (r.get("type") or "text") == "image"]
            texts = [r for r in primary if (r.get("type") or "text") != "image"]
            seen: set[str] = set()
            want_img = min(MOPYEONG_IMAGE_TARGET, target)
            picked = _pick_items_diverse(imgs, want_img, rng, exclude_ids=seen)
            for r in picked:
                seen.add(str(r["id"]))
            picked += _pick_items_diverse(
                texts, target - len(picked), rng, exclude_ids=seen,
            )
            for r in picked:
                seen.add(str(r["id"]))
            if len(picked) < target:
                picked += _pick_items_diverse(
                    primary, target - len(picked), rng, exclude_ids=seen,
                )
            if len(picked) < target:
                picked += _pick_items_diverse(
                    cands, target - len(picked), rng, exclude_ids=seen,
                )
            used = {r["doc_group"] for r in picked}
            _commit(slot, picked[:target], used, target)
            continue

        if slot == "csat_synthetic":
            texts = [r for r in cands if (r.get("type") or "text") != "image"]
            picked, used = _pick_by_doc_group(texts, target, rng, prefer_small=True)
            if len(picked) < target:
                more, more_u = _pick_by_doc_group(
                    [r for r in cands if r["doc_group"] not in used],
                    target - len(picked), rng, prefer_small=True,
                )
                picked.extend(more)
                used |= more_u
            _commit(slot, picked, used, target)
            continue

        if slot == "geomjeonggosi":
            # Prefer item-crop images (hidden-test modality) then text MCQs.
            by_dg: dict[str, list[dict]] = defaultdict(list)
            for r in cands:
                by_dg[r["doc_group"]].append(r)
            keys = list(by_dg.keys())
            rng.shuffle(keys)
            keys.sort(
                key=lambda g: (
                    -sum(1 for x in by_dg[g] if (x.get("type") or "text") == "image"),
                    len(by_dg[g]),
                    rng.random(),
                )
            )
            picked_all: list[dict] = []
            used_all: set[str] = set()
            for dg in keys:
                if len(picked_all) >= target:
                    break
                chunk = by_dg[dg]
                room = target - len(picked_all)
                if room <= 0:
                    break
                picked_all.extend(chunk[:room])
                used_all.add(dg)
            _commit(slot, picked_all[:target], used_all, target)
            continue

        if slot == "cpa_exam":
            # Prefer text MCQ/서술; keep a small image slice (rest via top-up).
            texts = [r for r in cands if (r.get("type") or "text") != "image"]
            imgs = [r for r in cands if (r.get("type") or "text") == "image"]
            cpa1 = [r for r in texts if str(r.get("source") or "").startswith("cpa1")]
            cpa2 = [r for r in texts if str(r.get("source") or "").startswith("cpa2")]
            n1 = max(1, (target - 8) // 2)
            p1, u1 = _pick_by_doc_group(cpa1, n1, rng, prefer_small=True)
            p2, u2 = _pick_by_doc_group(
                [r for r in cpa2 if r["doc_group"] not in u1],
                (target - 8) - len(p1),
                rng,
                prefer_small=True,
            )
            have = p1 + p2
            used = u1 | u2
            if len(have) < target - 8:
                leftover = [r for r in texts if r["doc_group"] not in used]
                more, more_used = _pick_by_doc_group(
                    leftover, (target - 8) - len(have), rng, prefer_small=True,
                )
                have.extend(more)
                used |= more_used
            # up to 8 CPA item crops for NONCSAT image balance
            img_left = [r for r in imgs if r["doc_group"] not in used]
            pi, ui = _pick_by_doc_group(
                img_left, min(8, target - len(have)), rng, prefer_small=True,
            )
            have.extend(pi)
            used |= ui
            if len(have) < target:
                leftover = [r for r in cands if r["doc_group"] not in used]
                more, more_used = _pick_by_doc_group(
                    leftover, target - len(have), rng, prefer_small=True,
                )
                have.extend(more)
                used |= more_used
            _commit(slot, have[:target], used, target)
            continue

        picked, used = _pick_by_doc_group(cands, target, rng, prefer_small=True)
        _commit(slot, picked, used, target)

    # Ensure a minimum phone-augmented image slice (hidden test is images).
    def _top_up_images(
        slot: str,
        want: int,
        *,
        prefer_subjects: tuple[str, ...] | None = None,
        avoid_subjects: tuple[str, ...] = (),
    ) -> None:
        """Add item-crop images up to ``want``, without exceeding slot target."""
        nonlocal frozen, frozen_dgs
        cap = TARGETS.get(slot, 10**9)
        slot_n = sum(1 for r in frozen if r.get("frozen_slot") == slot)
        have = sum(
            1 for r in frozen
            if r.get("frozen_slot") == slot and (r.get("type") or "text") == "image"
        )
        if have >= want or slot_n >= cap:
            return
        cands = [
            r for r in buckets.get(slot, [])
            if (r.get("type") or "text") == "image"
            and r["doc_group"] not in frozen_dgs
            and r.get("unit") == "item"
        ]
        if slot.startswith("csat_"):
            cands = [
                r for r in cands
                if _csat_subject_bucket(r) not in set(avoid_subjects)
            ]
            if prefer_subjects:
                pref = set(prefer_subjects)
                cands.sort(
                    key=lambda r: (
                        0 if _csat_subject_bucket(r) in pref else 1,
                        rng.random(),
                    )
                )
            else:
                rng.shuffle(cands)
        else:
            rng.shuffle(cands)
        by_dg: dict[str, list[dict]] = defaultdict(list)
        for r in cands:
            by_dg[r["doc_group"]].append(r)
        # keep sorted order of first-seen groups from cands
        seen_dg: list[str] = []
        for r in cands:
            dg = r["doc_group"]
            if dg not in seen_dg:
                seen_dg.append(dg)
        for dg in seen_dg:
            chunk = by_dg[dg]
            if have >= want or slot_n >= cap:
                break
            room = cap - slot_n
            take = chunk[: max(0, min(len(chunk), room, want - have))]
            if not take:
                break
            for r in take:
                r = dict(r)
                r["frozen_slot"] = slot
                r["frozen_version"] = args.version
                r["origin"] = _origin_of(r)
                r["subject_canon"] = subject_canon(r)
                frozen.append(r)
                have += 1
                slot_n += 1
            frozen_dgs.add(dg)
            slot_counts[slot] = slot_counts.get(slot, 0) + len(take)

    def _swap_csat_images_to_floor(floor: int) -> None:
        """If CSAT slots are full, swap text rows for unused images."""
        nonlocal frozen, frozen_dgs
        have = sum(
            1 for r in frozen
            if r.get("gold") == "CSAT" and (r.get("type") or "text") == "image"
        )
        if have >= floor:
            return
        avoid = {"제2외국어"}
        prefer = ("수학", "과탐", "사탐", "국어", "영어", "한국사")
        cand_imgs = [
            r for r in buckets.get("csat_kice", []) + buckets.get("csat_mopyeong", [])
            if (r.get("type") or "text") == "image"
            and r.get("unit") == "item"
            and subject_canon(r) not in avoid
            and str(r.get("id")) not in {x["id"] for x in frozen}
        ]
        cand_imgs.sort(
            key=lambda r: (
                0 if subject_canon(r) in prefer else 1,
                0 if r["doc_group"] in frozen_dgs else 1,  # prefer already-held sheets
                rng.random(),
            )
        )
        # Drop softest CSAT text rows (제2 first, then excess text subjects).
        def _drop_key(r: dict) -> tuple:
            if (r.get("type") or "text") == "image":
                return (9, 0, "")
            if r.get("gold") != "CSAT":
                return (9, 0, "")
            sc = subject_canon(r)
            return (0 if sc == "제2외국어" else 1, -len(r.get("text") or ""), r["id"])

        while have < floor and cand_imgs:
            drop_i = None
            for i, r in sorted(enumerate(frozen), key=lambda iv: _drop_key(iv[1])):
                if _drop_key(r)[0] >= 9:
                    continue
                if r.get("frozen_slot") not in ("csat_kice", "csat_mopyeong"):
                    continue
                drop_i = i
                break
            if drop_i is None:
                break
            dropped = frozen.pop(drop_i)
            img = dict(cand_imgs.pop(0))
            img["frozen_slot"] = dropped.get("frozen_slot") or "csat_kice"
            img["frozen_version"] = args.version
            img["origin"] = _origin_of(img)
            img["subject_canon"] = subject_canon(img)
            frozen.append(img)
            frozen_dgs.add(img["doc_group"])
            have += 1
            print(
                f"[frozen] swap text→image: drop {dropped.get('id')} "
                f"add {img.get('id')} ({subject_canon(img)})",
                file=sys.stderr,
            )

    _swap_csat_images_to_floor(CSAT_IMAGE_FLOOR)
    # NONCSAT images: 검정고시 crops first, then CPA (avoid 산인공).
    _top_up_images("geomjeonggosi", 15)
    _top_up_images("cpa_exam", 10)
    non_img = sum(
        1 for r in frozen
        if r.get("gold") == "NONCSAT" and (r.get("type") or "text") == "image"
    )
    if non_img < NONCSAT_IMAGE_FLOOR:
        _top_up_images("geomjeonggosi", NONCSAT_IMAGE_FLOOR)
        _top_up_images("cpa_exam", NONCSAT_IMAGE_FLOOR)

    def _norm_pass(tag: str) -> None:
        nonlocal frozen
        before_n = len(frozen)
        before_img = sum(1 for r in frozen if (r.get("type") or "text") == "image")
        frozen = _normalize_frozen_images(frozen, rng)
        after_img = sum(1 for r in frozen if (r.get("type") or "text") == "image")
        if len(frozen) != before_n or after_img != before_img:
            print(
                f"[frozen] phone_aug[{tag}] dropped: "
                f"{before_n}→{len(frozen)} images {before_img}→{after_img}",
                file=sys.stderr,
            )

    _norm_pass("initial")
    # phone_aug may have dropped images — swap then normalize newcomers.
    _swap_csat_images_to_floor(CSAT_IMAGE_FLOOR)
    _norm_pass("after_swap")
    for r in frozen:
        r["subject_canon"] = subject_canon(r)
        r.setdefault("origin", _origin_of(r))
        r["frozen_version"] = args.version

    # Pad slot gaps first (esp. casual), then generic fill — never invent CSAT.
    slot_counts = Counter(r.get("frozen_slot") for r in frozen)
    have_ids = {r["id"] for r in frozen}
    for slot, target in TARGETS.items():
        have = slot_counts.get(slot, 0)
        if have >= target:
            continue
        need = target - have
        cands = [
            r for r in buckets.get(slot, [])
            if r["id"] not in have_ids and r["doc_group"] not in frozen_dgs
        ]
        # For casual, doc_group exclusivity is less critical — allow same-side top-up.
        if slot == "casual_qa" and len(cands) < need:
            cands = [
                r for r in buckets.get(slot, [])
                if r["id"] not in have_ids
            ]
        rng.shuffle(cands)
        for r in cands[:need]:
            rr = dict(r)
            rr["frozen_slot"] = slot
            rr["frozen_version"] = args.version
            rr["origin"] = _origin_of(rr)
            rr["subject_canon"] = subject_canon(rr)
            frozen.append(rr)
            have_ids.add(rr["id"])
            frozen_dgs.add(rr["doc_group"])
        print(
            f"[frozen] pad slot {slot}: +{min(need, len(cands))} "
            f"(now {slot_counts.get(slot, 0) + min(need, len(cands))}/{target})",
            file=sys.stderr,
        )

    # Trim overshoot (image swaps / pads) back to exact slot targets.
    slot_counts = Counter(r.get("frozen_slot") for r in frozen)
    trimmed: list[dict] = []
    kept: dict[str, int] = defaultdict(int)
    # Prefer keeping images when trimming CSAT overshoot from swaps.
    frozen_sorted = sorted(
        frozen,
        key=lambda r: (
            0 if (r.get("type") or "text") == "image" else 1,
            r.get("id") or "",
        ),
    )
    for r in frozen_sorted:
        slot = r.get("frozen_slot") or ""
        cap = TARGETS.get(slot)
        if cap is None:
            continue
        if kept[slot] >= cap:
            continue
        trimmed.append(r)
        kept[slot] += 1
    if len(trimmed) != len(frozen):
        print(
            f"[frozen] trimmed {len(frozen)} → {len(trimmed)} to hit slot caps",
            file=sys.stderr,
        )
    frozen = trimmed
    frozen_dgs = {r["doc_group"] for r in frozen if r.get("doc_group")}

    # refresh slot counts after image drop/normalize
    slot_counts = Counter(r.get("frozen_slot") for r in frozen)
    for slot, target in TARGETS.items():
        gaps[slot] = max(0, target - slot_counts.get(slot, 0))

    # train = everything whose doc_group is not in frozen
    train = [r for r in pool if r["doc_group"] not in frozen_dgs]
    # hard split by source-year to avoid optimistic leakage
    train = [r for r in train if str(r.get("source") or "") not in FROZEN_ONLY_SOURCES]
    # also drop exact id collisions
    frozen_ids = {r["id"] for r in frozen}
    train = [r for r in train if r["id"] not in frozen_ids]

    # FROZEN_ONLY leftovers (same years as holdout, not selected into the 150)
    # stay out of train on purpose — write them for audit, not for learning.
    train_ids = {x["id"] for x in train}
    remainder_rows = []
    for r in pool:
        if r["id"] in frozen_ids or r["id"] in train_ids:
            continue
        rr = dict(r)
        rr["holdout_remainder"] = True
        rr["origin"] = _origin_of(rr)
        rr["subject_canon"] = subject_canon(rr)
        remainder_rows.append(rr)

    # stable sort
    frozen.sort(key=lambda r: (r.get("frozen_slot", ""), r["id"]))
    train.sort(key=lambda r: r["id"])

    frozen_path = out_dir / "frozen_eval.jsonl"
    train_path = out_dir / "train_pool.jsonl"
    remainder_path = out_dir / "holdout_remainder.jsonl"
    meta_path = out_dir / "FROZEN_EVAL.md"

    # refuse overwrite of different content without version bump notice
    if frozen_path.is_file():
        old = frozen_path.read_bytes()
        print(
            f"[frozen] replacing existing {frozen_path} "
            f"(previous sha256={hashlib.sha256(old).hexdigest()})",
            file=sys.stderr,
        )

    _write_jsonl(frozen_path, frozen)
    _write_jsonl(train_path, train)
    _write_jsonl(remainder_path, remainder_rows)
    digest = _sha256_file(frozen_path)

    # refresh pool.jsonl as annotated union pointer? keep as train+frozen for inventory
    # Write annotated full pool snapshot for layout probe / audit
    full_path = out_dir / "pool.jsonl"
    _write_jsonl(full_path, annotate_rows(pool))

    lines = [
        f"# FROZEN_EVAL {args.version}",
        "",
        "**Do not edit** `data/frozen_eval.jsonl`. If the design changes, write "
        f"`frozen_eval_{args.version}_next.jsonl` (or bump version) and re-measure.",
        "",
        f"- file: `data/frozen_eval.jsonl`",
        f"- n: **{len(frozen)}**",
        f"- SHA256: `{digest}`",
        f"- seed: `{args.seed}`",
        f"- train remainder: `data/train_pool.jsonl` (n={len(train)})",
        "",
        "## Slot fill",
        "",
        "| slot | target | filled | gap |",
        "|---|---:|---:|---:|",
    ]
    for slot, target in TARGETS.items():
        lines.append(
            f"| {slot} | {target} | {slot_counts.get(slot, 0)} | {gaps.get(slot, target)} |"
        )
    lines += [
        "",
        f"**Total target:** {sum(TARGETS.values())} · "
        f"**filled:** {len(frozen)} · "
        f"**open gaps:** {sum(gaps.values())}",
        "",
        "## Gaps (must fill before claiming ranking power)",
        "",
    ]
    for slot, g in gaps.items():
        if g <= 0:
            continue
        lines.append(f"- `{slot}` gap={g}")
    if sum(gaps.values()) == 0:
        lines.append("- none")
    lines += [
        "",
        f"## Design ({args.version})",
        "",
        "- Headline balance: **CSAT 150 / NONCSAT 150**.",
        "- CSAT origin split: `csat_kice` 100 / `csat_mopyeong` 25 / "
        "`csat_synthetic` 25 (each row has `origin` + `subject_canon`).",
        "- CSAT-기출 = kice+mopyeong; CSAT-비기출 = synthetic "
        "(kNN-overfit check = synthetic acc vs 기출 acc).",
        "- `subject_canon` ∈ {" + ", ".join(SUBJECT_CANON) + "}; raw PDF name stays in `domain`.",
        "- Subject quotas inside **csat_kice**: "
        + ", ".join(f"{k} {v}" for k, v in CSAT_SUBJECT_QUOTAS.items()) + ".",
        "- Text+image allocated **jointly** per subject (same doc_group may supply both).",
        f"- CSAT image floor ≥ {CSAT_IMAGE_FLOOR}; 제2외국어 capped at "
        f"{CSAT_SUBJECT_QUOTAS['제2외국어']}.",
        "- Frozen-only year split: kice_2021, kice_2025, mopyeong_2026_09 (+image).",
        f"- Holdout remainder: `holdout_remainder.jsonl` n={len(remainder_rows)}.",
        "- `geomjeonggosi` (고졸 검정 객관식) replaces dropped `saningong` 실기 안내문.",
        "- NONCSAT images from CPA / 검정고시 item crops (not 산인공).",
        "- `kmmlu_acct` (Accounting/Taxation) is separate from other KMMLU.",
    ]
    lines += [
        "",
        "## Split rules",
        "",
        "1. Unit of holdout = `doc_group` (연도·회차·과목 / 자격 종목).",
        "2. text·image of the same item share `text_fp` → same side.",
        "3. Image rows are item crops (`unit=item`) when harvested via "
        "`build_pool_images.py`.",
        "4. Train only on `train_pool.jsonl`. Eval headline on `frozen_eval.jsonl`.",
        "5. Layout probe: `python eval/layout_probe.py --data data/frozen_eval.jsonl`",
        "",
        "## Gold mix (in-memory before write)",
        "",
        f"- {dict(Counter(r['gold'] for r in frozen))}",
        f"- types: {dict(Counter(r.get('type') or 'text' for r in frozen))}",
        f"- subject_canon: "
        f"{dict(Counter(r.get('subject_canon') for r in frozen if r['gold']=='CSAT'))}",
        "",
    ]

    # --- Measured verification: re-read the file we just wrote ---
    measured = _load_jsonl(frozen_path)
    m_type = Counter(r.get("type") or "text" for r in measured)
    m_gold = Counter(r.get("gold") for r in measured)
    m_slot = Counter(r.get("frozen_slot") for r in measured)
    m_canon = Counter(
        r.get("subject_canon") for r in measured if r.get("gold") == "CSAT"
    )
    m_csat_img = sum(
        1 for r in measured
        if r.get("gold") == "CSAT" and (r.get("type") or "text") == "image"
    )
    m_img = m_type.get("image", 0)
    m_foreign = m_canon.get("제2외국어", 0)
    verify_lines = [
        "## Measured (re-read from file)",
        "",
        f"- n={len(measured)} gold={dict(m_gold)} types={dict(m_type)}",
        f"- CSAT images={m_csat_img} (floor {CSAT_IMAGE_FLOOR}) · "
        f"all images={m_img}",
        f"- subject_canon CSAT: {dict(m_canon)}",
        f"- slots: {dict(m_slot)}",
        "",
    ]
    lines += verify_lines
    print("\n".join(verify_lines), file=sys.stderr)

    problems: list[str] = []
    if len(measured) != sum(TARGETS.values()):
        problems.append(f"n={len(measured)} want {sum(TARGETS.values())}")
    if m_gold.get("CSAT", 0) != 150 or m_gold.get("NONCSAT", 0) != 150:
        problems.append(f"gold imbalance {dict(m_gold)}")
    if m_csat_img < CSAT_IMAGE_FLOOR:
        problems.append(f"CSAT images {m_csat_img} < floor {CSAT_IMAGE_FLOOR}")
    m_non_img = sum(
        1 for r in measured
        if r.get("gold") == "NONCSAT" and (r.get("type") or "text") == "image"
    )
    if m_non_img < NONCSAT_IMAGE_FLOOR:
        problems.append(
            f"NONCSAT images {m_non_img} < floor {NONCSAT_IMAGE_FLOOR}"
        )
    if any(str(r.get("source") or "").startswith("saningong") for r in measured):
        problems.append("saningong rows still present in frozen")
    if m_foreign > CSAT_SUBJECT_QUOTAS["제2외국어"] + 3:
        problems.append(
            f"제2외국어 CSAT {m_foreign} > soft cap "
            f"{CSAT_SUBJECT_QUOTAS['제2외국어']}+3"
        )
    for slot, target in TARGETS.items():
        got = m_slot.get(slot, 0)
        if got != target:
            problems.append(f"slot {slot}={got} want {target}")
    # kice subject quotas (allow ±2)
    kice_rows = [r for r in measured if r.get("frozen_slot") == "csat_kice"]
    kice_canon = Counter(r.get("subject_canon") for r in kice_rows)
    for subj, q in CSAT_SUBJECT_QUOTAS.items():
        got = kice_canon.get(subj, 0)
        if abs(got - q) > 2:
            problems.append(f"kice {subj}={got} want {q}±2")

    # Image path hygiene: repo-relative POSIX only, and files must exist.
    missing_imgs = [
        r.get("id") for r in measured
        if ((r.get("type") or "") == "image" or r.get("image_path") or r.get("image_path_rel"))
        and resolve_image(r, root=ROOT) is None
    ]
    win_paths = [
        r.get("id") for r in measured
        if looks_like_windows_abs(str(r.get("image_path") or ""))
        or looks_like_windows_abs(str(r.get("image_path_rel") or ""))
    ]
    if missing_imgs:
        problems.append(
            f"{len(missing_imgs)} images unreachable: {missing_imgs[:5]}"
        )
    if win_paths:
        problems.append(
            f"{len(win_paths)} Windows/absolute image paths: {win_paths[:5]}"
        )

    if problems:
        msg = "[frozen] VERIFY FAIL:\n  - " + "\n  - ".join(problems)
        print(msg, file=sys.stderr)
        lines += ["## Verify", "", "FAIL:", *[f"- {p}" for p in problems], ""]
        meta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if args.strict_verify:
            raise SystemExit(msg)
    else:
        print(
            "[frozen] VERIFY OK (mix + image paths reachable from ROOT)",
            file=sys.stderr,
        )
        lines += [
            "## Verify",
            "",
            "- OK (re-read matches floors/quotas; all images resolve via ROOT)",
            "",
        ]

    # Append layout-probe numbers (best-effort; never fail the freeze)
    lines += ["## Layout probe (at freeze time)", ""]
    try:
        import subprocess
        for mode in ("skeleton", "image", "both"):
            p = subprocess.run(
                [sys.executable, str(ROOT / "eval" / "layout_probe.py"),
                 "--data", str(frozen_path), "--mode", mode],
                capture_output=True, cwd=str(ROOT),
            )
            raw = (p.stdout or b"") + b"\n" + (p.stderr or b"")
            out = raw.decode("utf-8", errors="replace").strip()
            lines.append(f"### mode=`{mode}`")
            lines.append("```")
            lines.append(out[-1200:] if out else f"(exit {p.returncode})")
            lines.append("```")
            lines.append("")
    except Exception as exc:
        lines.append(f"- probe skipped: {exc}")
        lines.append("")

    meta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {frozen_path}  sha256={digest}", file=sys.stderr)
    print(f"wrote {train_path}  n={len(train)}", file=sys.stderr)
    print(f"wrote {remainder_path}  n={len(remainder_rows)}", file=sys.stderr)
    print(f"wrote {meta_path}", file=sys.stderr)
    print(digest)


if __name__ == "__main__":
    main()
