"""공개/대체 VLM으로 extract 캐시 만들기 (FactChat 대신 OpenAI 호환 엔드포인트).

스키마는 csatgate/extract.py 의 EXTRACT_SYSTEM 과 동일.
나온 캐시는 fit_eval_stacker_cached --eval-cache 에 넣어서 FactChat v14와 비교.

예:
    export OPENAI_BASE_URL=…
    export OPENAI_API_KEY=…
    python eval/experiments/run_open_vlm_extract.py --model <vlm-id> --limit 5
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from csatgate.extract import EXTRACT_SYSTEM, parse_extract  # noqa: E402
from csatgate.input_surface import is_image_item  # noqa: E402
from eval.run_baseline_frozen import _load_jsonl, _resolve_image  # noqa: E402

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".webp": "image/webp"}


class OpenAICompatBackend:
    """chat.completions (비전 data URL)."""

    def __init__(self, model: str, temperature: float | None) -> None:
        from openai import OpenAI
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("FACTCHAT_API_KEY"),
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
        )
        self.model = model
        self.temperature = temperature

    def chat(self, system: str, user):  # noqa: ANN001
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        result = self.client.chat.completions.create(**kwargs)
        return result.choices[0].message.content or ""


def _user_payload(item: dict):
    if is_image_item(item):
        path = _resolve_image(item)
        if path is None:
            raise FileNotFoundError(item.get("id"))
        mime = MIME.get(path.suffix.lower(), "image/png")
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return [
            {"type": "text", "text": "Extract fields from this exam-style image."},
            {"type": "image_url",
             "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
    return str(item.get("text") or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=ROOT / "data" / "frozen_eval.jsonl")
    ap.add_argument("--model", required=True, help="VLM model id")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path,
                    default=ROOT / ".factchat_cache" / "extracts_open_vlm.jsonl")
    args = ap.parse_args()

    items = _load_jsonl(args.items)
    if args.limit > 0:
        items = items[: args.limit]

    backend = OpenAICompatBackend(args.model, args.temperature)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.is_file():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(str(json.loads(line).get("id") or ""))

    n_new = 0
    with args.out.open("a", encoding="utf-8") as f:
        for it in items:
            iid = str(it["id"])
            if iid in done:
                continue
            try:
                user = _user_payload(it)
                raw = backend.chat(EXTRACT_SYSTEM, user)
                m = re.search(r"\{[\s\S]*\}", raw)
                blob = json.loads(m.group(0) if m else raw)
                extract_dict = parse_extract(blob).to_public_dict()
                row = {
                    "id": iid,
                    "gold": it.get("gold"),
                    "extract": extract_dict,
                    "raw": raw[:2000],
                    "backend": "open_vlm",
                    "model": args.model,
                    "temperature": args.temperature,
                }
            except Exception as exc:  # noqa: BLE001
                row = {"id": iid, "gold": it.get("gold"), "error": f"{type(exc).__name__}: {exc}",
                       "backend": "open_vlm", "model": args.model}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            n_new += 1
            print(f"[open_vlm] {n_new} {iid}", flush=True)

    print(f"[open_vlm] appended {n_new} -> {args.out}")
    print("다음: fit_eval_stacker_cached --eval-cache 에 이 파일 지정")


if __name__ == "__main__":
    main()
