"""런 조건 기록 → artifacts/run_manifests/<tag>_<timestamp>.json

예:
    python eval/experiments/write_run_manifest.py --tag vlm_pilot --seed 0 --temperature 0
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "artifacts" / "run_manifests"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def _pkg(name: str) -> str:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "?"))
    except Exception:
        return "missing"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    # --temperature 가 있으면 그걸 기록, 없으면 FACTCHAT_TEMPERATURE
    temp_env = os.environ.get("FACTCHAT_TEMPERATURE")
    temperature = args.temperature
    if temperature is None and temp_env is not None:
        try:
            temperature = float(temp_env)
        except ValueError:
            temperature = None

    payload = {
        "tag": args.tag,
        "utc": datetime.now(timezone.utc).isoformat(),
        "cwd": str(ROOT),
        "git_sha": _git_sha(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            "openai": _pkg("openai"),
            "numpy": _pkg("numpy"),
            "sklearn": _pkg("sklearn"),
            "joblib": _pkg("joblib"),
        },
        "env": {
            "FACTCHAT_MODE": os.environ.get("FACTCHAT_MODE"),
            "FACTCHAT_TEMPERATURE": temp_env,
            "has_FACTCHAT_API_KEY": bool(os.environ.get("FACTCHAT_API_KEY")),
        },
        "seed": args.seed,
        "temperature": temperature,
        "note": args.note,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = OUT_DIR / f"{args.tag}_{stamp}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[manifest] -> {path}")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
