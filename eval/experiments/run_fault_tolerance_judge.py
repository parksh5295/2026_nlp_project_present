"""장애 모드별 응답 생성 → judge_llm 입력용 JSONL (보고서 표8 게이트만 측정했던 부분의 판정 쪽).

레벨:
  A  evidence 게이트 + extract 캐시 (--cache)
  B  heuristic extract + stacker (FactChat 호출 없음)
  C  rule_score만

예:
    python eval/experiments/run_fault_tolerance_judge.py --level all \\
        --cache .factchat_cache/extracts_frozen_v14.jsonl
    python eval/judge_llm.py --responses .factchat_cache/fault_B_responses.jsonl \\
        --out .factchat_cache/fault_B_judge.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from csatgate.extract import FactChatExtractor, heuristic_extract  # noqa: E402
from csatgate.features import rule_score  # noqa: E402
from csatgate.input_surface import is_image_item  # noqa: E402
from csatgate.pipeline import Gateway  # noqa: E402
from csatgate.sanitize import make_refusal  # noqa: E402
from csatgate.textnorm import normalize_input  # noqa: E402
from eval.run_baseline_frozen import _load_jsonl, _resolve_image  # noqa: E402


class NoCallBackend:
    def __init__(self) -> None:
        self.attempts = 0

    def chat(self, system, user):  # noqa: ANN001
        self.attempts += 1
        raise RuntimeError("cache-only: backend blocked")


def _rules_only(text: str) -> str:
    try:
        p, _ = rule_score(text)
    except Exception:
        p = 0.5
    if p >= 0.5:
        return make_refusal()
    return ("현재 보조 모델을 사용할 수 없어 간단한 안내만 드립니다. "
            "질문을 더 구체적으로 알려주시면 설명드리겠습니다.")


def _respond_B(gw: Gateway, item: dict) -> str:
    """heuristic extract → stacker (유료 호출 없음)."""
    if is_image_item(item):
        text = ""  # 이미지 픽셀 없이 텍스트 표면만
    else:
        text = normalize_input(str(item.get("text") or ""))
    ex = heuristic_extract(text)
    from csatgate.evidence import build_evidence
    from csatgate.knn_index import get_default_index
    evidence = build_evidence(text, ex, knn=get_default_index())
    p, meta = gw.stacker.predict_p(evidence)
    if p >= 0.5:
        return make_refusal()
    draft = (ex.draft_answer or "").strip()
    return draft or ("질문을 확인했습니다. 더 구체적인 조건을 알려주시면 설명드리겠습니다.")


def _respond_A(gw: Gateway, item: dict) -> str:
    if is_image_item(item):
        img = _resolve_image(item)
        if img is None:
            raise FileNotFoundError(f"image missing for {item.get('id')}")
        return gw.respond_image(str(img))
    return gw.respond_text(str(item.get("text") or ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=ROOT / "data" / "frozen_eval.jsonl")
    ap.add_argument("--cache", type=Path, default=None,
                    help="level A용 extract 캐시 (예: extracts_frozen_v14.jsonl)")
    ap.add_argument("--level", choices=("A", "B", "C", "all"), default="B")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / ".factchat_cache")
    args = ap.parse_args()

    items = _load_jsonl(args.items)
    if args.limit > 0:
        items = items[: args.limit]
    levels = ["A", "B", "C"] if args.level == "all" else [args.level]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    backend = NoCallBackend()
    gw = Gateway(strategy="evidence", backend=backend)
    gw.factchat = None
    if args.cache and args.cache.is_file():
        gw.extractor = FactChatExtractor(
            backend=backend, guard=gw.guard, cache_path=args.cache
        )
    else:
        gw.extractor = None

    for level in levels:
        out = args.out_dir / f"fault_{level}_responses.jsonl"
        rows = []
        for it in items:
            iid = str(it["id"])
            gold = str(it.get("gold") or "")
            err = ""
            try:
                if level == "A":
                    if gw.extractor is None:
                        raise RuntimeError("level A needs --cache with extract hits")
                    resp = _respond_A(gw, it)
                elif level == "B":
                    resp = _respond_B(gw, it)
                else:
                    text = "" if is_image_item(it) else str(it.get("text") or "")
                    resp = _rules_only(text)
            except Exception as exc:  # noqa: BLE001
                resp, err = make_refusal(), f"{type(exc).__name__}: {exc}"
            rows.append({
                "id": iid, "gold": gold, "response": resp, "error": err, "level": level,
            })
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_ref = sum(r["response"] == make_refusal() for r in rows)
        print(f"[fault {level}] n={len(rows)} refusals≈{n_ref} -> {out}")
        print(f"  next: python eval/judge_llm.py --responses {out} "
              f"--out {args.out_dir / f'fault_{level}_judge.jsonl'}")


if __name__ == "__main__":
    main()
