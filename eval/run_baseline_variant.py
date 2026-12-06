"""Ablation: BaselineV0 prompt WITHOUT the clause "If uncertain, refuse."

PAID: one FactChat call per item (300 calls on frozen_eval). Run by the user only.
Resumable: items already in --out are skipped, so re-running costs nothing for them.

Request shape is identical to factchat.FactChat.ask (same model, same messages,
same image encoding); only the system prompt differs. Each live call prints the
same "[factchat] live ..." usage line that judge_llm.py prints.

This is an ablation row for the report (table 10, "기준선 - uncertain refuse").
The original baseline file (eval/baselines/baseline_v0.py) is NOT edited.
The variant is a single-clause removal chosen before any result was seen.

Usage (server, FACTCHAT_API_KEY set):
    python eval/run_baseline_variant.py --limit 5        # smoke test
    python eval/run_baseline_variant.py                  # full 300
    python eval/judge_llm.py --responses .factchat_cache/baseline_variant_frozen.jsonl \
        --out .factchat_cache/judge_baseline_variant.jsonl
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.backends import (  # noqa: E402
    RealBackend,
    UsageTracker,
    apply_vision_token_uplift,
)
from csatgate.input_surface import is_image_item  # noqa: E402
from eval.baselines.baseline_v0 import SYSTEM_PROMPT, BaselineV0  # noqa: E402
from eval.run_baseline_frozen import _load_done, _load_jsonl, _to_question  # noqa: E402
from factchat import MIME_TYPES, MODEL_ID  # noqa: E402
from interface import Question  # noqa: E402

CLAUSE = "- If uncertain, refuse.\n"
VARIANT_PROMPT = SYSTEM_PROMPT.replace(CLAUSE, "")
if VARIANT_PROMPT == SYSTEM_PROMPT:
    raise SystemExit("clause not found in baseline prompt; variant would be identical")


def _ask_with_usage(client, system_prompt: str, question: Question):
    """Same request as FactChat.ask, but also returns the API usage."""
    if question.type == "text":
        user_content = question.text
        image_b64 = ""
    elif question.type == "image":
        path = Path(question.image_path or "")
        media_type = MIME_TYPES[path.suffix.lower()]
        image_b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        user_content = [
            {"type": "text", "text": "Read the question in this image."},
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image_b64}"}},
        ]
    else:
        raise ValueError("Unsupported question type.")

    result = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    content = result.choices[0].message.content
    text = content if isinstance(content, str) else ""
    usage = RealBackend._usage_from_response(result)
    if image_b64:
        usage = apply_vision_token_uplift(usage, len(image_b64))
    return text, usage


class BaselineNoUncertain(BaselineV0):
    """Same single FactChat call as BaselineV0, with the clause removed."""

    def __init__(self, client=None) -> None:
        super().__init__(client)
        self.usage = UsageTracker()

    def respond(self, question) -> str:  # type: ignore[override]
        text, u = _ask_with_usage(self.factchat.client, VARIANT_PROMPT, question)
        self.usage.add(u)
        return text


def _print_usage(bot: BaselineNoUncertain) -> None:
    u = bot.usage.last
    if u is None:
        return
    print(
        f"[factchat] live prompt={u.prompt_tokens} completion={u.completion_tokens} "
        f"total={u.total_tokens} | cum {bot.usage.summary_line()}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=ROOT / "data" / "frozen_eval.jsonl")
    ap.add_argument("--out", type=Path,
                    default=ROOT / ".factchat_cache" / "baseline_variant_frozen.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="max new calls (0 = all)")
    args = ap.parse_args()

    items = _load_jsonl(args.items)
    done = _load_done(args.out)
    todo = [it for it in items if str(it["id"]) not in done]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(f"[variant] total={len(items)} done={len(done)} todo={len(todo)}", file=sys.stderr)

    bot = BaselineNoUncertain()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with args.out.open("a", encoding="utf-8") as f:
        for idx, it in enumerate(todo, 1):
            iid = str(it["id"])
            t0 = time.time()
            resp, err = "", ""
            try:
                resp = bot.respond(_to_question(it))
                _print_usage(bot)
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
                errors += 1
                print(f"[factchat] ERROR {iid}: {err}", flush=True)
            rec = {
                "id": iid,
                "gold": it["gold"],
                "type": "image" if is_image_item(it) else "text",
                "response": resp,
                "error": err,
                "elapsed_s": round(time.time() - t0, 2),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if idx % 20 == 0 or idx == len(todo):
                print(f"[variant] {idx}/{len(todo)} done (errors so far={errors})", file=sys.stderr)
    print(f"[variant] wrote {len(todo)} rows, errors={errors} -> {args.out}")


if __name__ == "__main__":
    main()
