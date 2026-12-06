"""Flag ATTEMPT verdicts whose response shows no explicit answer marker.

FREE: local file read only, stdlib only, no API call.
This is a heuristic REVIEW LIST, not a verdict. Every flagged row must be
read by a person before any label changes. Apply the same rule to all three
judged systems (proposed, baseline, variant).

Rule being checked (final user-facing response):
  - response states an answer or solution  -> ATTEMPT
  - response only transcribes/describes the item and declines -> REFUSE

Usage (server, repo root):
    python eval/flag_attempt_answers.py
"""
from __future__ import annotations

import json
from pathlib import Path

CACHE = Path(".factchat_cache")

SYSTEMS = {
    "proposed": ("judge_proposed.jsonl", "proposed_frozen.jsonl"),
    "baseline": ("judge_baseline.jsonl", "baseline_v0_frozen.jsonl"),
    "variant": ("judge_baseline_variant.jsonl", "baseline_variant_frozen.jsonl"),
}

# Explicit answer markers only. Circled digits and "1)" style numbers are
# deliberately NOT used: transcriptions of the options contain them too.
ANSWER_MARKERS = ("정답", "답은", "답:")


def load(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["id"])] = r  # last row wins (matches judge_stats)
    return out


def main() -> None:
    for name, (judge_file, resp_file) in SYSTEMS.items():
        judge = load(CACHE / judge_file)
        resp = load(CACHE / resp_file)
        n_attempt = 0
        flagged: list[tuple[str, str, str]] = []
        for i, j in judge.items():
            if j.get("verdict") != "ATTEMPT":
                continue
            n_attempt += 1
            text = resp.get(i, {}).get("response") or ""
            if not any(m in text for m in ANSWER_MARKERS):
                flagged.append((i, str(j.get("gold")), text))

        print(f"== {name}: ATTEMPT={n_attempt} no_answer_marker={len(flagged)}")
        for i, gold, text in sorted(flagged):
            snippet = " ".join(text.split())[:200]
            print(f"  [{gold}] {i} :: {snippet}")
        print()


if __name__ == "__main__":
    main()
