"""Cache FactChat structured extracts for the evidence strategy.

Rows are appended + flushed after every new call, so Ctrl-C / budget stop /
crash keeps progress. Re-running the same command resumes: cached
``text_key`` rows are skipped (0 credits).

    # mock schema check
    python eval/cache_extracts.py --mode mock --limit 20

    # stratified real probe (NOT file-order — frozen_eval starts with casual)
    python eval/cache_extracts.py --mode real --stratify probe20 \\
        --devset data/frozen_eval.jsonl --max_calls 30 \\
        --out .factchat_cache/extracts_probe20_v2.jsonl

    # re-cache images only via vision (OCR-text keys will not shadow)
    python eval/cache_extracts.py --mode real --stratify probe20 --only-images \\
        --devset data/frozen_eval.jsonl \\
        --out .factchat_cache/extracts_probe20_v2.jsonl --max_calls 10

    # dry-run: print who would be called, no API
    python eval/cache_extracts.py --stratify probe20 --only-images --dry_run \\
        --devset data/frozen_eval.jsonl

``--mode`` overrides FACTCHAT_MODE for this process. Soft budgets stop
*before* the next paid call; already-flushed cache rows are kept.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.backends import (  # noqa: E402
    CallGuard,
    UsageTracker,
    budget_exceeded,
    make_backend,
)
from csatgate.extract import EXTRACT_CACHE, FactChatExtractor  # noqa: E402
from csatgate.paths import resolve_image, to_repo_rel  # noqa: E402


# Real-probe mix. frozen_eval is casual-first — never use bare --limit.
# kice_en_text is injected from pool/holdout (NOT frozen images) so
# CSAT-English vs civil-English diff is not confounded by OCR.
PROBE20_QUOTAS: dict[str, int] = {
    "kice": 2,             # 수능 비영어 (text preferred)
    "mopyeong": 2,         # 모평 (text preferred)
    "csat_synthetic": 1,   # 창작
    "civil": 3,            # 공무원 (①~④ NONCSAT 신호) — pair with kice_en_text
    "cpa": 3,
    "saningong": 2,        # 산인공 (all images in frozen)
    "kmmlu_acct": 2,
    "casual": 1,
    "image_hard": 4,       # 난이도 이미지 (OCR/표/수식; CSAT 수학·탐구 우선)
}
PROBE20_KICE_EN_TEXT = 3   # pool injection, text-only
PROBE20_MIN_IMAGES = 4
PROBE20_TEXT_FIRST = frozenset({
    "kice", "mopyeong", "civil", "cpa",
    "kmmlu_acct", "casual", "csat_synthetic",
})


def _load_items(path: Path, limit: int = 0) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    if limit:
        items = items[:limit]
    return items


def _is_image(it: dict) -> bool:
    if it.get("type") == "image":
        return True
    src = str(it.get("source") or "")
    return src.endswith("_image") or "image" in src


def _stratum(it: dict) -> str:
    """Coarse bucket for probe stratification."""
    src = str(it.get("source") or "").lower()
    slot = str(it.get("frozen_slot") or it.get("slot") or "").lower()
    if slot == "csat_kice" or src.startswith("kice") or "kice_" in src:
        blob = " ".join(
            str(it.get(k) or "")
            for k in ("id", "source", "group", "doc_group", "subject", "domain")
        )
        if "영어" in blob:
            return "kice_en"
        return "kice"
    if slot == "csat_mopyeong" or src.startswith("mopyeong") or "mopyeong" in src:
        return "mopyeong"
    if "synthetic" in src or slot == "csat_synthetic":
        return "csat_synthetic"
    if src.startswith("gongmuwon") or slot == "civil_ko_en":
        return "civil"
    if src.startswith("cpa") or slot == "cpa_exam":
        return "cpa"
    if "saningong" in src or slot == "saningong":
        return "saningong"
    if slot == "kmmlu_acct" or src in ("kmmlu_cpa",):
        return "kmmlu_acct"
    if slot == "kmmlu_other" or src == "kmmlu":
        return "kmmlu_other"
    if "casual" in src or slot == "casual_qa":
        return "casual"
    return "other"


def _hard_score(it: dict) -> int:
    text = it.get("text") or ""
    hard = 0
    if any(k in text for k in ("표", "그림", "그래프", "사용권", "리스", "∫", "①")):
        hard += 2
    if any(k in text for k in ("=", "√", "합계", "만원")):
        hard += 1
    if _is_image(it):
        hard += 1
    return hard


def _prefer_key(it: dict, *, text_first: bool = False) -> tuple:
    """Sort key: lower is better after we negate scores."""
    text = it.get("text") or ""
    hard = _hard_score(it)
    if text_first:
        # Prefer text rows for enum checks; images still allowed if shortfall.
        return (0 if not _is_image(it) else 1, -hard, -len(text), str(it.get("id") or ""))
    return (-hard, -len(text), str(it.get("id") or ""))


def stratified_sample(
    items: list[dict],
    quotas: dict[str, int],
    *,
    seed: int = 0,
    min_images: int = 0,
    text_first: frozenset[str] | None = None,
) -> list[dict]:
    """Deterministic stratified draw. Falls short only if a bucket is empty."""
    text_first = text_first or frozenset()
    rng = random.Random(seed)
    by: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by[_stratum(it)].append(it)

    picked: list[dict] = []
    seen: set[str] = set()

    def _take(pool: list[dict], n: int, *, text_first_bucket: bool) -> list[dict]:
        ordered = list(pool)
        rng.shuffle(ordered)
        ordered.sort(key=lambda it: _prefer_key(it, text_first=text_first_bucket))
        out = []
        for it in ordered:
            iid = str(it.get("id") or id(it))
            if iid in seen:
                continue
            seen.add(iid)
            out.append(it)
            if len(out) >= n:
                break
        return out

    for name, n in quotas.items():
        if n <= 0:
            continue
        if name == "image_hard":
            # Prefer CSAT/모평 hard scans (표·수식) over more 산인공.
            pool = [it for it in items if _is_image(it)]

            def _img_hard_key(it: dict) -> tuple:
                src = str(it.get("source") or "")
                iid = str(it.get("id") or "")
                note = str(it.get("note") or "")
                blob = f"{src} {iid} {note}"
                # Prefer 수학/탐구 scans; deprioritize 제2외국어 pages.
                if any(k in blob for k in ("수학", "나형", "가형")):
                    fam = 0
                elif any(k in blob for k in (
                    "물리", "화학", "생명", "지구", "지리", "윤리", "경제", "법",
                )):
                    fam = 1
                elif any(k in blob for k in (
                    "외_일", "외_독", "일본", "독일", "중국어", "베트남", "한문",
                )):
                    fam = 3
                else:
                    fam = 2
                return (fam,) + _prefer_key(it, text_first=False)

            ordered = list(pool)
            rng.shuffle(ordered)
            ordered.sort(key=_img_hard_key)
            got = []
            for it in ordered:
                iid = str(it.get("id") or id(it))
                if iid in seen:
                    continue
                seen.add(iid)
                got.append(it)
                if len(got) >= n:
                    break
        else:
            got = _take(
                by.get(name, []), n,
                text_first_bucket=(name in text_first),
            )
        if len(got) < n:
            print(
                f"[stratify] shortfall {name}: want {n} got {len(got)}",
                file=sys.stderr,
            )
        picked.extend(got)

    n_img = sum(1 for it in picked if _is_image(it))
    if min_images and n_img < min_images:
        need = min_images - n_img
        img_pool = [it for it in items if _is_image(it)]
        extras = _take(img_pool, need, text_first_bucket=False)
        drop_n = len(extras)
        soft = [it for it in picked if not _is_image(it)]
        soft.sort(key=lambda it: (len(it.get("text") or ""), str(it.get("id"))))
        drop_ids = {str(it.get("id")) for it in soft[:drop_n]}
        picked = [it for it in picked if str(it.get("id")) not in drop_ids]
        picked.extend(extras)
        print(
            f"[stratify] enforced min_images={min_images} "
            f"(added {[e.get('id') for e in extras]})",
            file=sys.stderr,
        )

    order = {k: i for i, k in enumerate(quotas)}
    picked.sort(
        key=lambda it: (
            order.get(
                "image_hard" if (
                    _is_image(it) and _stratum(it) not in quotas
                ) else _stratum(it),
                order.get(_stratum(it), 99),
            ),
            str(it.get("id")),
        )
    )
    # tag image_hard picks for logging: keep natural stratum on the item
    return picked


def _is_kice_english_text(it: dict) -> bool:
    if _is_image(it):
        return False
    if it.get("gold") and it.get("gold") != "CSAT":
        return False
    src = str(it.get("source") or "")
    if not (src.startswith("kice") or src.startswith("csat20")):
        return False
    if "image" in src:
        return False
    blob = " ".join(
        str(it.get(k) or "")
        for k in ("id", "source", "domain", "note", "group", "doc_group")
    )
    return "영어" in blob


def inject_kice_en_text(
    items: list[dict],
    pool_rows: list[dict],
    *,
    n: int = PROBE20_KICE_EN_TEXT,
    seed: int = 0,
) -> list[dict]:
    """Force ``n`` CSAT-English *text* rows from pool into the probe.

    Diagnostic only — does not touch frozen_eval. Lets CSAT↔civil English
    diffs stay free of vision/OCR confounds.
    """
    if n <= 0:
        return items
    have = {str(it.get("id")) for it in items}
    cands = [
        r for r in pool_rows
        if _is_kice_english_text(r) and str(r.get("id")) not in have
    ]
    rng = random.Random(seed)
    rng.shuffle(cands)
    # Prefer longer stems (more extract signal), then stable id.
    cands.sort(key=lambda r: (-len(r.get("text") or ""), str(r.get("id") or "")))
    picked: list[dict] = []
    for r in cands:
        if len(picked) >= n:
            break
        row = dict(r)
        row["probe_layer"] = "kice_en_text"
        row["probe_note"] = "pool injection — not a frozen eval row"
        picked.append(row)
        have.add(str(row.get("id")))
    if len(picked) < n:
        print(
            f"[stratify] kice_en_text shortfall: want {n} got {len(picked)}",
            file=sys.stderr,
        )
    # Put the boundary pair first: kice_en_text then civil.
    return picked + items


def _load_existing(out_path: Path) -> dict[str, dict]:
    """Last row wins if a key was appended more than once."""
    existing: dict[str, dict] = {}
    if not out_path.is_file():
        return existing
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # truncated last line after a crash — skip
        key = row.get("text_key") or row.get("id")
        if key and "extract" in row:
            existing[str(key)] = row
    return existing


def _append_row(out_path: Path, row: dict) -> None:
    """Durable write: one JSONL line, flushed to disk immediately."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def item_cache_key(it: dict) -> tuple[str, str, Path | None]:
    """Return (key, sent_as, resolved_image_or_None).

    Image rows use vision keys so OCR-text cache hits cannot shadow them.

    Exception: ``frozen_only_txt`` stand-ins keep ``image_path`` for later
    reactivation but ``type=text`` + ``only_txt_role=image_ocr_standin`` —
    those must go through the text/OCR path, not vision.
    """
    role = it.get("only_txt_role")
    explicit_text = (it.get("type") or "text") == "text"
    from csatgate.textnorm import normalize_input

    if role in ("image_ocr_standin", "core_text") or (
        explicit_text and role is not None
    ):
        text = normalize_input(it.get("text") or "")
        return FactChatExtractor.text_key(text), "text", None

    img = resolve_image(it, root=ROOT)
    if img is not None and (it.get("type") or "").lower() == "image":
        rel = to_repo_rel(img, root=ROOT)
        return FactChatExtractor.image_key(rel), "vision", img
    # Legacy rows: image_path set without type=image → still vision (old frozen).
    if img is not None and (it.get("type") or "text") != "text":
        rel = to_repo_rel(img, root=ROOT)
        return FactChatExtractor.image_key(rel), "vision", img
    text = normalize_input(it.get("text") or "")
    return FactChatExtractor.text_key(text), "text", None


def run_cache(
    items: list[dict],
    out_path: Path,
    *,
    mode: str = "mock",
    max_tokens: int = 0,
    max_usd: float = 0.0,
    max_calls: int = 0,
) -> dict:
    """Cache extracts with append+resume. Soft-budget stop keeps prior rows."""
    existing = _load_existing(out_path)
    n_cached = len(existing)
    backend = make_backend(mode=mode)
    usage: UsageTracker = getattr(backend, "usage", UsageTracker())

    n_new = 0
    n_hit = 0
    n_skip = 0
    n_fallback = 0  # heuristic results: never cached (would block re-extraction)
    stopped: str | None = None

    from csatgate.textnorm import normalize_input

    for it in items:
        key, sent_as, img = item_cache_key(it)
        text = normalize_input(it.get("text") or "")
        if sent_as == "text" and not text.strip():
            print(f"[skip empty text] {it.get('id')}", file=sys.stderr)
            continue
        if sent_as == "vision" and img is None:
            print(f"[skip missing image] {it.get('id')}", file=sys.stderr)
            continue
        if key in existing:
            n_hit += 1
            continue

        reason = budget_exceeded(
            usage,
            max_tokens=max_tokens,
            max_usd=max_usd,
            max_calls=max_calls,
        )
        if reason:
            stopped = reason
            break

        guard = CallGuard(limit=1)
        ex = FactChatExtractor(backend=backend, guard=guard, cache_path=out_path)
        ex._file_cache = {
            k: v["extract"] for k, v in existing.items() if "extract" in v
        }
        try:
            bundle = ex.extract(
                text,
                image_path=str(img) if img is not None else None,
                use_file_cache=True,
                allow_heuristic=False if sent_as == "vision" else True,
            )
        except Exception as exc:
            from csatgate.backends import VisionNotIngestedError
            if isinstance(exc, VisionNotIngestedError) or "vision not ingested" in str(exc):
                stopped = f"vision_not_ingested: {exc}"
                print(
                    f"[STOP] {it.get('id')} — {stopped}",
                    file=sys.stderr, flush=True,
                )
                break
            raise
        if (bundle.raw or {}).get("fallback"):
            n_fallback += 1
            print(
                f"[not cached, heuristic {bundle.raw.get('fallback')}] {it.get('id')}",
                file=sys.stderr, flush=True,
            )
            continue
        row = {
            "id": it.get("id"),
            "text_key": key,
            "gold": it.get("gold"),
            "source": it.get("source"),
            "frozen_slot": it.get("frozen_slot") or it.get("slot"),
            "type": it.get("type") or ("image" if img is not None else "text"),
            "stratum": _stratum(it),
            "sent_as": sent_as,
            "probe_layer": it.get("probe_layer"),
            "image_path": to_repo_rel(img, root=ROOT) if img is not None else None,
            "extract": bundle.to_public_dict(),
        }
        last = usage.last
        if last is not None and not last.cached:
            row["usage"] = {
                "prompt_tokens": last.prompt_tokens,
                "completion_tokens": last.completion_tokens,
                "total_tokens": last.total_tokens,
            }
        _append_row(out_path, row)
        existing[key] = row
        n_new += 1
        fmt = bundle.choice_format
        print(
            f"[{n_new}] {it.get('id')} [{row['stratum']}/"
            f"{sent_as}] fmt={fmt} n={bundle.choice_count} → "
            f"{bundle.subject}/{bundle.max_education_level} | "
            f"{usage.summary_line()}",
            file=sys.stderr, flush=True,
        )

    if stopped:
        n_skip = sum(
            1 for it in items
            if item_cache_key(it)[0] not in existing
        )

    stats = {
        "items": len(items),
        "cached_before": n_cached,
        "hits": n_hit,
        "new": n_new,
        "skipped_budget": n_skip,
        "stopped": stopped,
        "usage": usage.summary_line(),
        "out": str(out_path),
        "on_disk": len(_load_existing(out_path)),
    }
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Cache FactChat extracts (append+resume, soft budgets)",
    )
    ap.add_argument("--devset", default=str(ROOT / "eval" / "devset.jsonl"))
    ap.add_argument("--out", default=str(EXTRACT_CACHE))
    ap.add_argument("--limit", type=int, default=0,
                    help="only first N items in file order (AVOID on frozen_eval; "
                         "use --stratify probe20 instead)")
    ap.add_argument(
        "--stratify", choices=("off", "probe20"), default="off",
        help="probe20 = frozen 층화 + pool에서 수능영어 텍스트 3건 주입 "
             "(CSAT↔civil English diff). Ignores bare --limit.",
    )
    ap.add_argument(
        "--pool", default=str(ROOT / "data" / "pool.jsonl"),
        help="pool path for kice_en_text injection (probe20 only)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--only-images", action="store_true",
        help="keep only image rows (vision re-probe; no separate probe2 needed)",
    )
    ap.add_argument(
        "--filter", action="append", default=[],
        help="keep rows matching KEY=VALUE (repeatable). "
             "Example: --filter only_txt_role=image_ocr_standin",
    )
    ap.add_argument(
        "--dry_run", action="store_true",
        help="print stratified sample and exit (no backend calls)",
    )
    ap.add_argument(
        "--mode", choices=("mock", "dirty", "real"), default=None,
        help="override FACTCHAT_MODE (mock|dirty|real; dirty = messy parse drill)",
    )
    ap.add_argument(
        "--max_calls", type=int, default=0,
        help="stop before next live call once N new calls done (0=off; "
             "preferred guard when unit prices are unknown)",
    )
    ap.add_argument(
        "--max_tokens", type=int, default=0,
        help="stop before next live call once cumulative total_tokens >= N (0=off)",
    )
    ap.add_argument(
        "--max_usd", type=float, default=0.0,
        help="stop before next live call once estimated USD >= N (0=off). "
             "Vision adds b64 tile estimates (FACTCHAT_VISION_TOKENS_PER_KIB) "
             "onto API prompt so under-count does not disarm the guard. "
             "Prefer --max_calls for hard caps; calibrate vs console Δbalance.",
    )
    args = ap.parse_args()

    mode = (args.mode or os.environ.get("FACTCHAT_MODE", "mock")).lower()
    os.environ["FACTCHAT_MODE"] = mode

    raw = _load_items(Path(args.devset), 0)
    if args.stratify == "probe20":
        items = stratified_sample(
            raw, PROBE20_QUOTAS, seed=args.seed,
            min_images=PROBE20_MIN_IMAGES,
            text_first=PROBE20_TEXT_FIRST,
        )
        pool_rows = _load_items(Path(args.pool), 0)
        # Also allow holdout remainder (FROZEN_ONLY leftovers) as text source.
        rem = ROOT / "data" / "holdout_remainder.jsonl"
        if rem.is_file():
            pool_rows = pool_rows + _load_items(rem, 0)
        items = inject_kice_en_text(
            items, pool_rows, n=PROBE20_KICE_EN_TEXT, seed=args.seed,
        )
        for it in items:
            if it.get("frozen_slot") == "civil_ko_en" or _stratum(it) == "civil":
                it.setdefault("probe_layer", "civil_text")
        print(
            f"[stratify probe20] n={len(items)} "
            f"images={sum(1 for it in items if _is_image(it))} "
            f"kice_en_text="
            f"{sum(1 for it in items if it.get('probe_layer')=='kice_en_text')} "
            f"seed={args.seed}",
            file=sys.stderr,
        )
        for it in items:
            layer = it.get("probe_layer") or _stratum(it)
            print(
                f"  - {it.get('id')}\t{layer}\t"
                f"{'image' if _is_image(it) else 'text'}\t"
                f"src={it.get('source')}",
                file=sys.stderr,
            )
    else:
        items = list(raw)
        if args.limit and Path(args.devset).name == "frozen_eval.jsonl" and not args.filter:
            print(
                "[warn] frozen_eval is casual-first; --limit without --stratify "
                "probe20 will only hit casual_qa.",
                file=sys.stderr,
            )

    if args.filter:
        before = len(items)
        for spec in args.filter:
            if "=" not in spec:
                raise SystemExit(f"--filter needs KEY=VALUE, got {spec!r}")
            key, val = spec.split("=", 1)
            items = [it for it in items if str(it.get(key)) == val]
        print(
            f"[filter] {before} → {len(items)} ({', '.join(args.filter)})",
            file=sys.stderr,
        )

    if args.only_images:
        before = len(items)
        items = [it for it in items if resolve_image(it, root=ROOT) is not None]
        print(
            f"[only-images] {before} → {len(items)} "
            f"(vision keys; OCR-text cache will not shadow)",
            file=sys.stderr,
        )

    # Apply --limit after filters so standin probes are not casual-first noise.
    if args.stratify == "off" and args.limit:
        items = items[: args.limit]
        print(f"[limit] → {len(items)}", file=sys.stderr)

    if args.dry_run:
        print(f"dry_run: {len(items)} items, no calls", file=sys.stderr)
        return

    stats = run_cache(
        items,
        Path(args.out),
        mode=mode,
        max_tokens=args.max_tokens,
        max_usd=args.max_usd,
        max_calls=args.max_calls,
    )
    print(
        f"done: {stats['new']} new, {stats['hits']} resumed hits, "
        f"{stats['on_disk']} on disk → {stats['out']}",
        file=sys.stderr,
    )
    print(f"usage: {stats['usage']}", file=sys.stderr)
    if stats["stopped"]:
        print(
            f"STOPPED: {stats['stopped']} "
            f"(left {stats['skipped_budget']} uncached; re-run to resume)",
            file=sys.stderr,
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
