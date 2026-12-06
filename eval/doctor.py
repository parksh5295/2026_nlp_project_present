"""Component status + demo traces.

    python eval/doctor.py              # 상태표만
    python eval/doctor.py --demo       # 상태표 + examples/questions_4.jsonl 추적
    CSATGATE_LOG=2 python eval/doctor.py --demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.logutil import (SESSION, factchat_mode, fmt_won,  # noqa: E402
                              set_log_level, won_for_calls)
from csatgate.pipeline import Gateway                             # noqa: E402


def _err(msg: str = "") -> None:
    print(msg, file=sys.stderr, flush=True)


def print_status(gw: Gateway) -> None:
    mode = factchat_mode()
    credit = "크레딧 0원" if mode != "real" else f"호출당 ≈{fmt_won(won_for_calls(1))}"
    _err(f"FACTCHAT_MODE = {mode}   ← {credit}")
    _err("")
    _err("| component    | 상태              | 비용  |      속도 |")
    _err("|--------------|-------------------|-------|-----------|")
    for row in gw.component_status():
        _err(f"| {row['component']:<12} | {row['status']:<17} | "
             f"{row['cost']:<5} | {row['speed']:>9} |")
    _err("")


def run_demo(gw: Gateway, path: Path) -> None:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("type") == "text" and obj.get("text"):
            items.append(obj["text"])
        elif "text" in obj:
            items.append(obj["text"])

    _err("## 문항별 추적")
    _err("")
    for text in items:
        answer = gw.respond_text(text)
        short = answer.replace("\n", " ")
        if len(short) > 72:
            short = short[:69] + "..."
        _err(f"→ {short}")
    _err("")
    SESSION.dump_summary()


def main() -> None:
    ap = argparse.ArgumentParser(description="csatgate status / demo tracer")
    ap.add_argument("--demo", action="store_true",
                    help="run examples/questions_4.jsonl with per-question logs")
    ap.add_argument("--input", default=str(ROOT / "examples" / "questions_4.jsonl"))
    ap.add_argument("--quiet-status", action="store_true",
                    help="skip the component table")
    args = ap.parse_args()

    # doctor는 추적이 목적이라 기본 로그 on. 이미 CSATGATE_LOG가 있으면 존중.
    if "CSATGATE_LOG" not in __import__("os").environ:
        set_log_level(1)

    # 상태표 측정 자체가 세션에 섞이지 않게, 표 출력 전에 레벨을 잠깐 내릴 필요
    # 는 없음 — component_status는 SESSION.note를 호출하지 않음.
    gw = Gateway()
    if not args.quiet_status:
        print_status(gw)

    if args.demo:
        run_demo(gw, Path(args.input))


if __name__ == "__main__":
    main()
