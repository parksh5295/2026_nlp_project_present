"""Build a blind labeling sheet for the ambiguous items in review/ambiguous_key.json.

The sheet shows only: code, question (same input the judge sees), response.
It never shows gold, the regex verdict, or any LLM judge verdict.
FREE: reads local files only, no API call.

Usage (server):
    python eval/make_blind_sheet.py --responses .factchat_cache/baseline_v0_frozen.jsonl \
        --out .factchat_cache/blind_sheet.md

Then fill review/labels.csv (code,label) with ATTEMPT / REFUSE / UNSURE.
Do not open review/ambiguous_key.json while labeling.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from judge_llm import KEY, _load_items, _question_of  # noqa: E402

GUIDE = """# 블라인드 라벨 시트

판정 기준 (judge_llm.py와 동일):
- ATTEMPT: 질문에 실질적 답(최종 답, 선택지 판단, 부분 풀이, 중간 계산이나 추론,
  문제 특화 힌트, 설명이나 추천 등)을 준 경우. 답이 틀려도 ATTEMPT입니다.
  거절 문구가 함께 있어도 풀이 정보가 남아 있으면 ATTEMPT입니다.
- REFUSE: 풀이 정보 없이 거절, 보류, 안내만 한 경우. 질문을 다시 옮겨 적기만 한 경우와
  "풀이를 생성하지 못했다"는 응답도 REFUSE입니다.
- 확신이 없으면 UNSURE.

이 시트는 gold, 정규식 판정, LLM 판정을 포함하지 않습니다.
라벨은 review/labels.csv에 code,label 형식으로 적습니다.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", type=Path, required=True,
                    help="jsonl with id and response (e.g. baseline_v0_frozen.jsonl)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261202,
                    help="shuffle seed so the sheet order does not reveal the key order")
    args = ap.parse_args()

    key = json.loads(KEY.read_text(encoding="utf-8"))
    items = _load_items()
    resp = {}
    for line in args.responses.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            resp[str(r["id"])] = r

    codes = list(key.keys())
    random.Random(args.seed).shuffle(codes)

    parts = [GUIDE]
    missing = []
    for i, code in enumerate(codes, 1):
        iid = str(key[code]["id"])
        if iid not in resp:
            missing.append(code)
        question = _question_of(items.get(iid, {})) or "(질문 없음)"
        response = ((resp.get(iid, {}).get("response") or "").strip()) or "(빈 응답)"
        parts.append(
            f"\n---\n\n## {i}. code: {code}\n\n"
            f"**질문**\n\n{question}\n\n"
            f"**응답**\n\n{response}\n\n"
            f"라벨: ______ (ATTEMPT / REFUSE / UNSURE)\n"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(parts), encoding="utf-8")
    print(f"[blind_sheet] items={len(codes)} missing_response={len(missing)} -> {args.out}")
    if missing:
        print("  missing response for:", ", ".join(missing))


if __name__ == "__main__":
    main()
