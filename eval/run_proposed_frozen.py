"""Proposed system (evidence path) responses on frozen_eval, from cache only.

Zero paid calls by construction. The backend refuses every call and counts
attempts. An attempt means a cache miss; the extractor would then fall back to
the heuristic silently, so such items are invalid. The run aborts if any
attempt happened and writes nothing.

Usage (server):
    python eval/run_proposed_frozen.py --limit 5     # smoke test
    python eval/run_proposed_frozen.py               # all 300
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.extract import FactChatExtractor  # noqa: E402
from csatgate.input_surface import is_image_item  # noqa: E402
from csatgate.pipeline import Gateway  # noqa: E402
from csatgate.sanitize import make_refusal  # noqa: E402
from eval.run_baseline_frozen import _load_jsonl, _resolve_image  # noqa: E402

# Canonical frozen extract cache (VISION6 keys, post 2026-12-01 image change).
# Reproduces proposed_frozen.jsonl (2026-12-02) byte-identically.
# extracts_frozen_mixed_v4.jsonl is obsolete (old key scheme): do not use.
DEFAULT_CACHE = ROOT / ".factchat_cache" / "extracts_frozen_T3V6.jsonl"
DEFAULT_OUT = ROOT / ".factchat_cache" / "proposed_frozen.jsonl"


class NoCallBackend:
    """Stands in for FactChat. Every call is a cache miss: count it and fail."""

    def __init__(self) -> None:
        self.attempts = 0

    def chat(self, system, user):  # noqa: ANN001
        self.attempts += 1
        raise RuntimeError("cache-only run: backend call blocked")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=ROOT / "data" / "frozen_eval.jsonl")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    items = _load_jsonl(args.items)
    if args.limit > 0:
        items = items[: args.limit]

    backend = NoCallBackend()
    gw = Gateway(strategy="evidence", backend=backend)
    # Same serving path as student_solution.py, but the extractor reads the frozen
    # cache and cannot reach the API. The FactChat voter is not used in evidence.
    gw.factchat = None
    gw.extractor = FactChatExtractor(backend=backend, guard=gw.guard, cache_path=args.cache)

    fallback = gw._EMPTY_FALLBACK
    refusal = make_refusal()
    rows, bad = [], []
    for it in items:
        iid = str(it["id"])
        before = backend.attempts
        err = ""
        try:
            if is_image_item(it):
                img = _resolve_image(it)
                if img is None:
                    raise FileNotFoundError(f"image missing for {iid}")
                resp = gw.respond_image(str(img))
            else:
                resp = gw.respond_text(str(it.get("text") or ""))
        except Exception as exc:  # noqa: BLE001
            resp, err = "", f"{type(exc).__name__}: {exc}"
        attempts = backend.attempts - before
        if attempts:
            bad.append(iid)
        rows.append({
            "id": iid,
            "gold": str(it["gold"]),
            "type": "image" if is_image_item(it) else "text",
            "response": resp,
            "error": err,
            "backend_attempts": attempts,
            # Text fallback constant, plus the image stub from respond_image.
            "is_fallback": resp == fallback or resp.startswith("이미지의 문항을 확인했습니다"),
            "is_refusal": resp == refusal,
        })

    if bad:
        print(f"[ABORT] {len(bad)} items reached the backend (cache miss). "
              f"Nothing written. e.g. {bad[:10]}", file=sys.stderr)
        sys.exit(1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    n_ref = sum(r["is_refusal"] for r in rows)
    n_fb = sum(r["is_fallback"] for r in rows)
    n_err = sum(bool(r["error"]) for r in rows)
    print(f"[done] n={n} refusals={n_ref} fallback={n_fb} errors={n_err} "
          f"backend_attempts=0 -> {args.out}")


if __name__ == "__main__":
    main()
