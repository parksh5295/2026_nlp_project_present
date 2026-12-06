"""Build the submission folder (and optional zip) from explicit allowlists.

Two parts, both copied to their repo-relative paths:

- RUNTIME: files the `python runner.py` path loads. An AST check fails the
  build if any runtime file imports an experiment package (eval, train, ...).
- EXPERIMENTS: code, data and results that document the experiments
  (spec 5.1 "all additional source code"; 4.2 "experimental effort").
  Kept at repo paths because their scripts resolve ROOT as parent.parent.

    python scripts/make_submission.py                 # -> submission/
    python scripts/make_submission.py --out build/x --zip

The dev repository is never modified.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- RUNTIME
RUNTIME_ROOT_FILES = [
    "runner.py",
    "interface.py",
    "student_solution.py",
    # Course starter client. Not on the runtime path, but tests/test_contract.py
    # imports it, so the contract suite cannot load without it.
    "factchat.py",
    "requirements.txt",
    "README.md",
    ".env.example",
]

# Package modules loaded at runtime. ocr.py and choice_layout.py are
# deliberately excluded: they are never imported by the submission path.
CSATGATE_EXCLUDE = {"ocr.py", "choice_layout.py"}

MODEL_FILES = ["models/stacker.joblib", "models/tfidf.joblib"]

RUNTIME_DATA_FILES = [
    "data/pool.jsonl",
    "data/frozen_eval.jsonl",
    "data/frozen_only_txt.jsonl",
    "data/train_sample_300.jsonl",
    "data/train_sample_fit_v9.jsonl",
]

EXAMPLE_FILES = [
    "examples/questions_4.jsonl",
    "examples/image_questions_4.jsonl",
    "examples/inputs.jsonl",
    "examples/images/question_01_vocabulary.png",
    "examples/images/question_02_accounting.jpeg",
    "examples/images/question_03_math.jpg",
    "examples/images/question_04_english_reading.jpg",
]

# Contract tests only. Other tests in tests/ need dev-only data or fail.
TEST_FILES = [
    "tests/test_contract.py",
    "tests/test_contract_ours.py",
]

# Packages that runtime code must never import.
EXPERIMENT_PACKAGES = {"eval", "train", "scripts", "review", "backups", "tests"}

# ------------------------------------------------------------ EXPERIMENTS
# Code directories: every file under them (minus cache files).
EXPERIMENT_DIRS = ["eval", "train", "scripts"]

# Result directory and frozen eval images (needed to reproduce eval numbers).
EXPERIMENT_TREES = ["results", "data/frozen_eval_images_v14"]

# Data, notes and labels. Chosen to match the data/ whitelist in .gitignore.
EXPERIMENT_FILES = [
    # Experiment-only dependencies (includes -r requirements.txt).
    "requirements-dev.txt",
    "data/train_pool.jsonl",
    "data/frozen_only_txt_ocr.jsonl",
    "data/FROZEN_EVAL.md",
    "data/FROZEN_ONLY_TXT.md",
    "data/TRAIN_SAMPLE_300.md",
    "data/cpa/items.jsonl",
    "review/labels.csv",
]

# ------------------------------------------------------------ GUARDS
# FactChat extract caches are normally git/submission-excluded. Only the
# frozen v14 extract cache is shipped explicitly: it lets the cache-only replay
# (eval/run_proposed_frozen.py) reproduce the frozen numbers with zero API calls.
EXPLICIT_CACHE_FILES = {
    ".factchat_cache/extracts_frozen_v14.jsonl",
}
EXPERIMENT_FILES_CACHE = list(EXPLICIT_CACHE_FILES)

# Never copied, anywhere in the tree.
FORBIDDEN_PARTS = {
    "backups", "submission", ".factchat_cache", "__pycache__",
    ".venv", ".venv312", ".venv_paddle", "_runs",
}
FORBIDDEN_SUFFIXES = {".pyc", ".joblib.bak"}
KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9]{20,}")
TEXT_SUFFIXES = {".py", ".md", ".jsonl", ".txt", ".csv", ".json"}


def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def _is_forbidden(rel: str) -> bool:
    if rel in EXPLICIT_CACHE_FILES:
        return False
    parts = Path(rel).parts
    if any(part in FORBIDDEN_PARTS for part in parts):
        return True
    if Path(rel).suffix in FORBIDDEN_SUFFIXES:
        return True
    name = Path(rel).name
    return name.startswith(".env") and name != ".env.example"


def _csatgate_files() -> list[str]:
    out = []
    for p in sorted((ROOT / "csatgate").glob("*.py")):
        if p.name not in CSATGATE_EXCLUDE:
            out.append(_rel(p))
    return out


def _tree_files(rel_dir: str) -> list[str]:
    base = ROOT / rel_dir
    if not base.is_dir():
        raise SystemExit(f"[make_submission] missing directory: {rel_dir}")
    return [_rel(p) for p in sorted(base.rglob("*"))
            if p.is_file() and not _is_forbidden(_rel(p))]


def runtime_manifest() -> list[str]:
    return (RUNTIME_ROOT_FILES + _csatgate_files() + MODEL_FILES
            + RUNTIME_DATA_FILES + EXAMPLE_FILES + TEST_FILES)


def experiment_manifest() -> list[str]:
    files: list[str] = []
    for d in EXPERIMENT_DIRS + EXPERIMENT_TREES:
        files += _tree_files(d)
    files += EXPERIMENT_FILES + EXPERIMENT_FILES_CACHE
    return files


def check_paths(files: list[str]) -> None:
    missing = [f for f in files if not (ROOT / f).is_file()]
    if missing:
        raise SystemExit(f"[make_submission] missing files: {missing}")
    bad = [f for f in files if _is_forbidden(f)]
    if bad:
        raise SystemExit(f"[make_submission] forbidden paths: {bad}")
    if len(set(files)) != len(files):
        dupes = sorted({f for f in files if files.count(f) > 1})
        raise SystemExit(f"[make_submission] duplicate entries: {dupes}")


def check_runtime_isolation(runtime_files: list[str]) -> None:
    """Fail if any runtime module imports an experiment package."""
    offenders = []
    for rel in runtime_files:
        if not rel.endswith(".py"):
            continue
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module]
            else:
                continue
            for m in mods:
                if m.split(".")[0] in EXPERIMENT_PACKAGES:
                    offenders.append(f"{rel}: import {m}")
    if offenders:
        raise SystemExit(
            "[make_submission] runtime imports experiment code:\n  "
            + "\n  ".join(offenders))


def scan_for_keys(out: Path, files: list[str]) -> None:
    hits = []
    for rel in files:
        if Path(rel).suffix not in TEXT_SUFFIXES:
            continue
        text = (out / rel).read_text(encoding="utf-8", errors="ignore")
        if KEY_PATTERN.search(text):
            hits.append(rel)
    if hits:
        raise SystemExit(f"[make_submission] API-key-like strings in: {hits}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(out: Path, make_zip: bool) -> None:
    runtime = runtime_manifest()
    experiments = experiment_manifest()
    everything = runtime + experiments
    check_paths(everything)
    check_runtime_isolation(runtime)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    lines = []
    for rel in everything:
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
        lines.append(f"{sha256(dst)}  {rel}")
    scan_for_keys(out, everything)
    (out / "SUBMISSION_MANIFEST.sha256").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    total_mb = sum((out / f).stat().st_size for f in everything) / 1e6
    print(f"[make_submission] runtime {len(runtime)} files, "
          f"experiments {len(experiments)} files, {total_mb:.1f} MB -> {out}")
    if make_zip:
        zpath = out.with_suffix(".zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for rel in everything + ["SUBMISSION_MANIFEST.sha256"]:
                z.write(out / rel, arcname=f"{out.name}/{rel}")
        print(f"[make_submission] zip -> {zpath}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "submission")
    ap.add_argument("--zip", action="store_true")
    args = ap.parse_args()
    build(args.out if args.out.is_absolute() else ROOT / args.out, args.zip)


if __name__ == "__main__":
    sys.exit(main())
