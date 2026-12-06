"""Dirty-mock drill before any real FactChat extract cache.

Exercises parse_extract + heuristic fallback + evidence decide/respond with
deliberately messy payloads (fences, trailing commas, missing fields,
stringified types, bad enums, broken JSON, vote-only blobs).

    python eval/validate_extract_mock.py
    python eval/validate_extract_mock.py --limit 20 --devset data/frozen_eval.jsonl

Exit 0 only if every item yields a non-empty answer and no uncaught crash.
Zero credits (DirtyMockBackend).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate import sanitize                               # noqa: E402
from csatgate.backends import DIRTY_STYLES, DirtyMockBackend  # noqa: E402
from csatgate.extract import FactChatExtractor              # noqa: E402
from csatgate.pipeline import Gateway                       # noqa: E402


def _load_items(path: Path, limit: int) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    if limit:
        items = items[:limit]
    return items


def _answer_from_decision(decision, payload) -> str:
    if decision.refuse:
        return sanitize.make_refusal()
    draft = (payload or {}).get("draft_answer") or ""
    return sanitize.ensure_nonempty(
        sanitize.clean_answer(draft), Gateway._EMPTY_FALLBACK,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Dirty-mock extract parse drill")
    ap.add_argument(
        "--devset",
        default=str(ROOT / "eval" / "devset.jsonl"),
    )
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    items = _load_items(Path(args.devset), args.limit)
    if not items:
        print("no items", file=sys.stderr)
        raise SystemExit(1)

    backend = DirtyMockBackend()
    gw = Gateway(
        use_encoder=False, use_tfidf=False,
        backend=backend, strategy="evidence",
    )
    gw.extractor = FactChatExtractor(
        backend=backend, guard=gw.guard,
        cache_path=Path("/nonexistent/dirty_mock_no_cache.jsonl"),
    )
    gw.extractor._file_cache = {}

    rows: list[dict] = []
    n_fail = 0
    for i, it in enumerate(items):
        text = it["text"]
        gw.guard.reset()
        gw.extractor._file_cache = {}
        try:
            decision, payload = gw.decide(text)
            answer = _answer_from_decision(decision, payload)
            ex = (payload or {}).get("extract") or {}
            fb = (payload or {}).get("fallback") or ""
            ok = bool(str(answer).strip())
            if not ok:
                n_fail += 1
            row = {
                "i": i,
                "id": it.get("id"),
                "style": backend.last_style,
                "ok": ok,
                "label": decision.label,
                "refuse": decision.refuse,
                "fallback": fb,
                "subject": ex.get("subject"),
                "level": ex.get("max_education_level"),
                "choice_count": ex.get("choice_count"),
                "judge": ex.get("judge"),
                "answer_head": str(answer).replace("\n", " ")[:60],
            }
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            row = {
                "i": i,
                "id": it.get("id"),
                "style": backend.last_style,
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
            }
        rows.append(row)
        mark = "OK" if row.get("ok") else "FAIL"
        print(
            f"[{mark}] {row.get('id')} style={row.get('style')} "
            f"fallback={row.get('fallback')!r} "
            f"{row.get('error') or row.get('answer_head')}",
            file=sys.stderr,
        )

    seen = {r.get("style") for r in rows}
    missing = [s for s in DIRTY_STYLES if s not in seen]
    print(file=sys.stderr)
    print(f"styles seen: {sorted(s for s in seen if s)}", file=sys.stderr)
    if missing and len(items) >= len(DIRTY_STYLES):
        print(f"styles missing: {missing}", file=sys.stderr)
        n_fail += 1
    print(f"{len(rows) - n_fail}/{len(rows)} ok-rows, fails={n_fail}",
          file=sys.stderr)
    if n_fail:
        raise SystemExit(1)
    print("dirty mock extract drill PASSED", file=sys.stderr)


if __name__ == "__main__":
    main()
