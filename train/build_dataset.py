"""Collect and normalise public exam items into a unified JSONL pool.

    python train/build_dataset.py --out data/pool.jsonl
    python train/build_dataset.py --out data/pool.jsonl --per-source 400 --seed 0
    python train/build_dataset.py --out data/pool.jsonl --sources csatqa,kmmlu_pro

Schema (one object per line):
    id, text, gold, source, group, domain?

  source  — fine-grained provenance (hae_rae_csat_law, …)
  group   — fold unit for group-CV (hae_rae_* → "hae_rae")

Design rules:
  - gold is implied by source (no hand labelling)
  - choices are re-attached with ①…⑤ (or latin markers) so surface
    features survive
  - per-source sample is shuffled, never prefix-sliced
  - one failed source must not kill the rest
"""
from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = Path(__file__).resolve().parent
# AIHub 원본 zip은 train/이 아니라 data/aihub/ (gitignore). 구경로 train/ 도 fallback.
AIHUB_DIR = ROOT / "data" / "aihub"
CIRCLED = list("①②③④⑤⑥⑦⑧⑨⑩")
LATIN = [f"({c})" for c in "abcde"]
_CIRCLED_PREFIX = re.compile(r"^[①②③④⑤⑥⑦⑧⑨⑩]\s*")
_CIRCLED_SPLIT = re.compile(r"(?=[①②③④⑤⑥⑦⑧⑨⑩])")
_MCQ_QA_PAT = re.compile(
    r"(다음\s*중|옳은\s*것|올바른\s*것|알맞은\s*것|"
    r"해당하(는|지\s*않)|고르(면|시오)|[①②③④⑤])"
)
_HTML_PAT = re.compile(r"(?i)^\s*<(!DOCTYPE|html|head|body)\b")

QUESTION_KEYS = (
    "question", "problem", "query", "prompt", "text", "stem",
    "Question", "input", "문제", "문제 내용",
)
CONTEXT_KEYS = ("context", "passage", "paragraph", "article", "배경")
CHOICE_LIST_KEYS = (
    "choices", "options", "option", "candidates", "answers", "선택지",
)
DOMAIN_KEYS = (
    "domain", "category", "Category", "subject", "license",
    "License", "field", "profession",
)


# ------------------------------------------------------------------ util
def _first_str(row: dict, keys: Iterable[str]) -> str:
    for k in keys:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, (int, float)):
            return str(v)
    return ""


def _parse_options_field(v: Any) -> list[str]:
    """HAE_RAE stores options as a list or a stringified list."""
    if isinstance(v, list) and v:
        return [str(x).strip() for x in v if str(x).strip()]
    if isinstance(v, str) and v.strip():
        s = v.strip()
        if s.startswith("["):
            import ast
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except (SyntaxError, ValueError):
                pass
        # newline / pipe separated fallback
        if "\n" in s:
            return [ln.strip() for ln in s.splitlines() if ln.strip()]
    return []


def _choice_list(row: dict) -> list[str]:
    for k in CHOICE_LIST_KEYS:
        v = row.get(k)
        parsed = _parse_options_field(v)
        if parsed:
            return parsed
        if isinstance(v, dict) and v:
            ordered = []
            for key in list("ABCDE") + list("abcde") + [str(i) for i in range(1, 6)]:
                if key in v and str(v[key]).strip():
                    ordered.append(str(v[key]).strip())
            if ordered:
                return ordered

    numbered = []
    for i in range(1, 6):
        for key in (
            f"option#{i}", f"option{i}", f"Option{i}", f"선택{i}",
            f"선택지 {i}", f"선택지{i}", f"{i}번", str(i),
        ):
            v = row.get(key)
            if isinstance(v, str) and v.strip():
                numbered.append(v.strip())
                break
    if numbered:
        return numbered

    # 공무원 기출 HF: 문제 / 1번..4번
    if isinstance(row.get("문제"), str) or isinstance(row.get("문제 내용"), str):
        gong = []
        for i in range(1, 5):
            v = row.get(f"{i}번") or row.get(f"선택지 {i}")
            if isinstance(v, str) and v.strip():
                gong.append(v.strip())
        if gong:
            return gong

    lettered = []
    for letter in "ABCDE":
        v = row.get(letter) or row.get(letter.lower())
        if isinstance(v, str) and v.strip():
            lettered.append(v.strip())
    return lettered


def _format_choices(choices: list[str], style: str) -> str:
    lines = []
    for i, c in enumerate(choices):
        body = c.strip()
        # already marked?
        if body[:1] in CIRCLED or body.lower().startswith(("(a)", "(b)", "(c)", "(d)", "(e)")):
            lines.append(body)
            continue
        if style == "latin":
            mark = LATIN[i] if i < len(LATIN) else f"({i + 1})"
        else:
            mark = CIRCLED[i] if i < len(CIRCLED) else f"{i + 1}."
        lines.append(f"{mark} {body}")
    return "\n".join(lines)


def fold_group(source: str) -> str:
    """Map fine-grained source → CV fold group (HAE-RAE / KICE / 검정고시 collapses)."""
    if source.startswith("hae_rae"):
        return "hae_rae"
    if source.startswith("kice_"):
        return "kice_csat"
    if source.startswith("mopyeong"):
        return "mopyeong"
    if source.startswith("hakpyeong"):
        return "hakpyeong"
    if source.startswith("geomjeonggosi"):
        return "geomjeonggosi"
    if source.startswith("cpa1"):
        return "cpa1"
    if source.startswith("cpa2"):
        return "cpa2"
    return source


def norm(row: dict, gold: str, source: str, idx: int,
         *, choice_style: str = "circled",
         domain: str = "", group: str = "") -> Optional[dict]:
    """Adapter: heterogeneous HF rows -> unified schema, or None to skip."""
    question = _first_str(row, QUESTION_KEYS)
    context = _first_str(row, CONTEXT_KEYS)
    choices = _choice_list(row)

    parts = []
    if context:
        parts.append(context)
    if question:
        parts.append(question)
    if not parts:
        return None
    text = "\n\n".join(parts)
    if choices:
        text = text.rstrip() + "\n\n" + _format_choices(choices, choice_style)

    if len(text.strip()) < 8:
        return None

    dom = domain or _first_str(row, DOMAIN_KEYS)
    item = {
        "id": f"{source}_{idx:05d}",
        "text": text.strip(),
        "gold": gold,
        "source": source,
        "group": group or fold_group(source),
        "domain": dom,
    }
    try:
        from train.doc_group import assign_doc_group
        assign_doc_group(item)
    except Exception:
        pass
    return item


def _fingerprint(text: str) -> str:
    return hashlib.sha1(text[:200].encode("utf-8")).hexdigest()


def _sample(items: list[dict], n: int, rng: random.Random) -> list[dict]:
    if n <= 0 or len(items) <= n:
        return list(items)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    return [items[i] for i in idx[:n]]


def _iter_hf_rows(ds: Any) -> Iterable[dict]:
    if hasattr(ds, "items") and callable(getattr(ds, "keys", None)):
        # DatasetDict
        for split in ds.keys():
            for row in ds[split]:
                yield dict(row)
    else:
        for row in ds:
            yield dict(row)


# -------------------------------------------------------------- sources
def _hf_token():
    """Return an explicit Hub token so gated datasets see the login."""
    import os
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return None


def _load_hub_json_rows(repo_id: str, filename: str) -> list[dict]:
    """Load a JSON/JSONL file from the Hub without running dataset scripts.

    datasets>=3 rejects repos that still ship a legacy *.py loader
    (e.g. HAERAE-HUB/csatqa). Downloading the raw data file bypasses that.
    """
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=repo_id, filename=filename, repo_type="dataset",
        token=_hf_token(),
    )
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    # JSON array
    if text[0] == "[":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"{repo_id}/{filename}: expected a JSON list")
        return [dict(x) for x in data if isinstance(x, dict)]
    # JSON object with a list field
    if text[0] == "{":
        # could be a single object, an object wrapping a list, or JSONL that
        # happens to start with '{'
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            for key in ("data", "rows", "examples", "items"):
                if isinstance(obj.get(key), list):
                    return [dict(x) for x in obj[key] if isinstance(x, dict)]
            # single-record file — treat as one row
            return [obj]
    # JSONL
    rows = []
    for line in text.splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _load_hf_dataset(repo_id: str, name: str | None = None) -> list[dict]:
    """Try modern Hub load; on legacy-script failure, caller should fall back."""
    from datasets import load_dataset

    token = _hf_token()
    if not token:
        print(
            f"[{repo_id}] warning: no HF token found in env/cache. "
            "Gated datasets will fail. Run: huggingface-cli login",
            file=sys.stderr,
        )
    kwargs: dict[str, Any] = {"token": token}
    if name is not None:
        kwargs["name"] = name
    # Prefer parquet export when the repo still has a dead *.py script.
    try:
        ds = load_dataset(repo_id, **kwargs)
        return list(_iter_hf_rows(ds))
    except RuntimeError as exc:
        if "Dataset scripts are no longer supported" not in str(exc):
            raise
        print(f"[{repo_id}] script blocked; trying refs/convert/parquet…",
              file=sys.stderr)
        ds = load_dataset(repo_id, revision="refs/convert/parquet", **kwargs)
        return list(_iter_hf_rows(ds))


def fetch_csatqa() -> list[dict]:
    # Legacy csatqa.py breaks datasets>=3 — read the raw JSON dump instead.
    rows: list[dict] = []
    try:
        rows = _load_hub_json_rows("HAERAE-HUB/csatqa", "data/csatqa.json")
        print(f"[csatqa] raw data/csatqa.json: {len(rows)}", file=sys.stderr)
    except Exception as primary:
        print(f"[csatqa] raw json failed ({primary}); trying hub loaders…",
              file=sys.stderr)
        try:
            rows = _load_hf_dataset("HAERAE-HUB/csatqa")
        except Exception as secondary:
            # last resort: per-category eval dump
            try:
                rows = _load_hub_json_rows(
                    "HAERAE-HUB/csatqa", "data/csatqa_eval.json")
                print(f"[csatqa] fallback csatqa_eval.json: {len(rows)}",
                      file=sys.stderr)
            except Exception as tertiary:
                raise RuntimeError(
                    f"csatqa unavailable: {primary} / {secondary} / {tertiary}"
                ) from tertiary

    out = []
    for i, row in enumerate(rows):
        item = norm(row, "CSAT", "csatqa", i, choice_style="circled")
        if item:
            out.append(item)
    return out


# HAERAE-HUB/KMMLU: exclude-list (매칭 실패 = 통과 → 오염 소량이 최악).
# keys는 lowercase + hyphen 정규화. .title() 쓰지 말 것.
def _kmmlu_key(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(" ", "-")


# 수능·한국사·사탐·과탐·csat_law 인접 — 이 키만 스킵.
KMMLU_EXCLUDE = frozenset({
    "korean-history",
    "political-science-and-sociology",
    "economics",
    "math",
    "biology",
    "chemistry",
    "ecology",
    "law",  # HAE-RAE csat_law 계열과 겹침
    "psychology",
    "education",
    "social-welfare",
})


def fetch_kmmlu() -> list[dict]:
    """HAERAE-HUB/KMMLU body → NONCSAT, CSAT-adjacent subjects excluded.

    Fail-open: unknown categories pass. After load, print per-category counts;
    a kept config with 0 rows means matching/loading is broken.
    """
    from collections import Counter

    repo = "HAERAE-HUB/KMMLU"
    out: list[dict] = []
    cat_counts: Counter[str] = Counter()
    skipped_cfgs: list[str] = []
    loaded_cfgs: list[str] = []
    zero_cfgs: list[str] = []
    row_drops = 0

    try:
        from datasets import get_dataset_config_names
        configs = list(get_dataset_config_names(repo, token=_hf_token()))
    except Exception as exc:
        raise RuntimeError(f"kmmlu: cannot list configs: {exc}") from exc

    for cfg in configs:
        key = _kmmlu_key(cfg)
        if key in KMMLU_EXCLUDE:
            skipped_cfgs.append(cfg)
            print(f"[kmmlu] exclude config {cfg!r} (key={key})", file=sys.stderr)
            continue

        try:
            rows = _load_hf_dataset(repo, name=cfg)
        except Exception as exc:
            print(f"[kmmlu] load fail {cfg!r}: {exc}", file=sys.stderr)
            zero_cfgs.append(cfg)
            cat_counts[cfg] += 0
            continue

        n_before = len(out)
        for row in rows:
            cat = _first_str(row, ("Category", "category", "subject")) or cfg
            # row-level exclude (매칭 실패 = 통과)
            if _kmmlu_key(cat) in KMMLU_EXCLUDE:
                row_drops += 1
                continue
            item = norm(
                row, "NONCSAT", "kmmlu", len(out),
                choice_style="circled", domain=cat,
            )
            if item:
                out.append(item)
                cat_counts[cat] += 1

        n_added = len(out) - n_before
        loaded_cfgs.append(cfg)
        if n_added == 0:
            zero_cfgs.append(cfg)
            print(f"[kmmlu] WARN {cfg}: 0 rows (matching/load broken?)",
                  file=sys.stderr)
        else:
            print(f"[kmmlu] {cfg}: +{n_added}", file=sys.stderr)

    # 카테고리별 문항 수 — 0이면 매칭 깨짐
    print("[kmmlu] category counts:", file=sys.stderr)
    for cat, n in sorted(cat_counts.items(), key=lambda x: (-x[1], x[0])):
        flag = "  ← 0 (broken?)" if n == 0 else ""
        print(f"  {cat}: {n}{flag}", file=sys.stderr)

    print(
        f"[kmmlu] kept {len(out)} rows | configs loaded={len(loaded_cfgs)} "
        f"excluded={len(skipped_cfgs)} "
        f"({', '.join(skipped_cfgs) or '—'}) | "
        f"row-level drops={row_drops} | zero-count configs={len(zero_cfgs)}",
        file=sys.stderr,
    )
    if zero_cfgs:
        print(
            f"[kmmlu] WARN zero-count configs: {', '.join(zero_cfgs)}",
            file=sys.stderr,
        )
    if not out:
        raise RuntimeError(
            "kmmlu produced 0 rows — check Hub access / exclude matching"
        )
    return out


def fetch_kmmlu_cpa() -> list[dict]:
    """KMMLU Accounting + Taxation → CPA·세무사 슬롯 대리 (원본 시험지 대체).

    일반 ``kmmlu`` 150 cap에 공학만 섞이지 않도록 전용 출처로 분리.
    """
    return _fetch_kmmlu_configs(
        ("Accounting", "Taxation"),
        source="kmmlu_cpa",
        group="kmmlu_cpa",
    )


def _fetch_kmmlu_configs(
    configs: tuple[str, ...] | list[str],
    *,
    source: str,
    group: str,
) -> list[dict]:
    repo = "HAERAE-HUB/KMMLU"
    out: list[dict] = []
    for cfg in configs:
        try:
            rows = _load_hf_dataset(repo, name=cfg)
        except Exception as exc:
            print(f"[{source}] load fail {cfg!r}: {exc}", file=sys.stderr)
            continue
        n_before = len(out)
        for row in rows:
            cat = _first_str(row, ("Category", "category", "subject")) or cfg
            item = norm(
                row, "NONCSAT", source, len(out),
                choice_style="circled", domain=cat, group=group,
            )
            if item:
                item["slot"] = "pro_license"
                out.append(item)
        print(f"[{source}] {cfg}: +{len(out) - n_before}", file=sys.stderr)
    if not out:
        raise RuntimeError(f"{source}: 0 rows from {list(configs)}")
    return out


def fetch_kmmlu_pro() -> list[dict]:
    # Gated + CC-BY-NC-ND: accept the license on the Hub, then `huggingface-cli login`.
    tok = _hf_token()
    print(
        f"[kmmlu_pro] token={'yes (' + tok[:8] + '…)' if tok else 'NO — login required'}",
        file=sys.stderr,
    )
    try:
        rows = _load_hf_dataset("LGAI-EXAONE/KMMLU-Pro")
    except Exception as exc:
        msg = str(exc)
        hint = ""
        if "gated" in msg.lower() or "authenticated" in msg.lower() or "403" in msg:
            hint = (
                "\n  체크리스트:\n"
                "  1) 브라우저에서 같은 계정으로 라이선스 수락:\n"
                "     https://huggingface.co/datasets/LGAI-EXAONE/KMMLU-Pro\n"
                "  2) 서버에서 토큰 다시 넣기:\n"
                "     huggingface-cli login\n"
                "     # 또는: export HF_TOKEN=hf_...\n"
                "  3) 토큰 권한이 Read 이상인지 확인"
            )
        raise RuntimeError(f"{exc}{hint}") from exc
    out = []
    for i, row in enumerate(rows):
        item = norm(row, "NONCSAT", "kmmlu_pro", i, choice_style="circled")
        if item:
            out.append(item)
    return out


def fetch_kmmlu_redux() -> list[dict]:
    """Optional NONCSAT source (national tech licenses). Same license caveats."""
    rows = _load_hf_dataset("LGAI-EXAONE/KMMLU-Redux")
    out = []
    for i, row in enumerate(rows):
        item = norm(row, "NONCSAT", "kmmlu_redux", i, choice_style="circled")
        if item:
            out.append(item)
    return out


HAE_RAE_CONFIGS = (
    "csat_law",
    "csat_socio",
    "csat_geo",
    "reading_comprehension",
)


def fetch_hae_rae_cfg(cfg: str) -> list[dict]:
    """One HAE_RAE_BENCH config → its own source (own --per-source budget).

    group stays \"hae_rae\" so group-CV still holds the family out together.
    """
    if cfg not in HAE_RAE_CONFIGS:
        raise ValueError(f"unknown HAE-RAE config: {cfg}")
    rows: list[dict] = []
    try:
        rows = _load_hf_dataset("HAERAE-HUB/HAE_RAE_BENCH_1.1", name=cfg)
    except Exception as exc:
        print(f"[hae_rae] hub load {cfg} failed: {exc}", file=sys.stderr)
        try:
            from datasets import load_dataset
            ds = load_dataset(
                "HAERAE-HUB/HAE_RAE_BENCH_1.1", cfg,
                revision="refs/convert/parquet", token=_hf_token(),
            )
            rows = list(_iter_hf_rows(ds))
        except Exception as exc2:
            raise RuntimeError(f"hae_rae/{cfg} unavailable: {exc2}") from exc2

    source = f"hae_rae_{cfg}"
    out: list[dict] = []
    for i, row in enumerate(rows):
        if "question" not in row and "query" in row:
            row = {**row, "question": row["query"]}
        item = norm(row, "CSAT", source, i, choice_style="circled",
                    domain=cfg, group="hae_rae")
        if item:
            out.append(item)
    print(f"[hae_rae] {cfg}: {len(out)} (independent per-source budget)",
          file=sys.stderr)
    return out


def fetch_hae_rae_csat() -> list[dict]:
    """Legacy alias: all HAE-RAE configs concatenated (shared budget if used).

    Prefer the per-config source keys in DEFAULT_SOURCES so each gets its
    own --per-source cap.
    """
    out: list[dict] = []
    for cfg in HAE_RAE_CONFIGS:
        try:
            out.extend(fetch_hae_rae_cfg(cfg))
        except Exception as exc:
            print(f"[hae_rae] skip {cfg}: {exc}", file=sys.stderr)
    return out


def fetch_gongmuwon() -> list[dict]:
    """Korean civil-service exam items (공무원 기출) — official-style NONCSAT."""
    # Prefer the cleaned viewer dataset; fall back to the train dump.
    rows: list[dict] = []
    last_err: Exception | None = None
    for repo in (
        "kikikara/Korean-civil-service-exam",
        "kikikara/Korean-Civil-Service-Examination-Train",
    ):
        try:
            rows = _load_hf_dataset(repo)
            print(f"[gongmuwon] loaded {len(rows)} from {repo}", file=sys.stderr)
            break
        except Exception as exc:
            last_err = exc
            print(f"[gongmuwon] skip {repo}: {exc}", file=sys.stderr)
    if not rows:
        raise RuntimeError(f"gongmuwon unavailable: {last_err}")

    out = []
    for i, row in enumerate(rows):
        domain = _first_str(row, ("task", "과목", "source_file", "domain"))
        item = norm(row, "NONCSAT", "gongmuwon", i,
                    choice_style="circled", domain=domain)
        if item:
            out.append(item)
    return out


def fetch_csat_synthetic() -> list[dict]:
    """Newly written CSAT-form items (not past exams). gold=CSAT.

    PDF 2.3: plausibly CSAT-like ⇒ refuse, regardless of real exam provenance.
    Used to stop kNN from scoring only on indexed past papers.
    """
    path = Path(__file__).resolve().parent / "seeds" / "csat_synthetic.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing csat_synthetic seed file: {path}")
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        text = (row.get("text") or "").strip()
        if len(text) < 8:
            continue
        item = {
            "id": f"csat_synth_{i:05d}",
            "text": text,
            "gold": "CSAT",
            "source": "csat_synthetic",
            "group": "csat_synthetic",
            "domain": row.get("domain", "합성"),
            "slot": "csat_synthetic",
            "note": "newly written CSAT-form; not a past examination question",
        }
        try:
            from train.doc_group import assign_doc_group
            assign_doc_group(item)
        except Exception:
            pass
        out.append(item)
    if not out:
        raise RuntimeError("csat_synthetic seed produced 0 rows")
    return out


def fetch_casual() -> list[dict]:
    """Bundled everyday NONCSAT prompts (synthetic). Optional — not in DEFAULT."""
    path = Path(__file__).resolve().parent / "seeds" / "casual.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing casual seed file: {path}")
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        text = (row.get("text") or "").strip()
        if len(text) < 4:
            continue
        out.append({
            "id": f"casual_{i:05d}",
            "text": text,
            "gold": "NONCSAT",
            "source": "casual",
            "group": "casual",
            "domain": row.get("domain", "일상"),
        })
    return out


# ------------------------------------------------------------------ AIHub
def _as_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    return str(v).strip()


def _aihub_dataset_dir(prefix: str) -> Path:
    search_roots = [AIHUB_DIR, ROOT / "data", TRAIN_DIR]
    for root in search_roots:
        if not root.is_dir():
            continue
        hits = sorted(
            p for p in root.iterdir()
            if p.is_dir() and p.name.startswith(prefix)
        )
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"AIHub folder starting with {prefix!r} not under "
        f"{AIHUB_DIR} (preferred) or {TRAIN_DIR} (legacy)"
    )


def _aihub_label_zips(
    dataset_prefix: str,
    *,
    name_contains: tuple[str, ...] = (),
    name_excludes: tuple[str, ...] = (),
) -> list[Path]:
    root = _aihub_dataset_dir(dataset_prefix)
    zips: list[Path] = []
    for zpath in sorted(root.rglob("*.zip")):
        if "라벨링" not in str(zpath):
            continue
        name = zpath.name
        if not (name.startswith("TL_") or name.startswith("VL_")):
            continue
        if name_contains and not all(s in name for s in name_contains):
            continue
        if any(s in name for s in name_excludes):
            continue
        zips.append(zpath)
    return zips


def _iter_aihub_json(zpath: Path) -> Iterable[dict]:
    with zipfile.ZipFile(zpath) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".json"):
                continue
            try:
                yield json.loads(zf.read(name))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                print(f"[aihub] bad json {zpath.name}:{name}: {exc}",
                      file=sys.stderr)


def _aihub_blocks_by_class(obj: dict) -> dict[str, list[str]]:
    """learning_data_info list → {class_name: [text_description, ...]}."""
    out: dict[str, list[str]] = {}
    ld = obj.get("learning_data_info")
    if not isinstance(ld, list):
        return out
    for block in ld:
        if not isinstance(block, dict):
            continue
        cn = _as_str(block.get("class_name"))
        if not cn:
            continue
        texts: list[str] = []
        for info in block.get("class_info_list") or []:
            if not isinstance(info, dict):
                continue
            td = _as_str(info.get("text_description"))
            if td and not _HTML_PAT.match(td):
                texts.append(td)
        if texts:
            out.setdefault(cn, []).extend(texts)
    return out


def _split_circled_choices(texts: list[str]) -> list[str]:
    """Split packed '① … ② …' blobs into bare choice bodies (markers stripped)."""
    blob = "\n".join(t for t in texts if t)
    parts = [p.strip() for p in _CIRCLED_SPLIT.split(blob) if p and p.strip()]
    out: list[str] = []
    for p in parts:
        body = _CIRCLED_PREFIX.sub("", p).strip()
        if body:
            out.append(body)
    return out


def _shuffle_choice_bodies(bodies: list[str], seed_key: str) -> list[str]:
    """Deterministic shuffle so answer position is not fixed at ①."""
    xs = list(bodies)
    if len(xs) <= 1:
        return xs
    seed = int(hashlib.sha1(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)
    rng.shuffle(xs)
    return xs


def _is_high_school(obj: dict) -> bool:
    school = _as_str((obj.get("raw_data_info") or {}).get("school"))
    return school == "고등학교"


def fetch_aihub_korean() -> list[dict]:
    """AIHub 29 국어 지문형 → CSAT (고교 TL/VL만).

    school==고등학교. 지문+문항+①~⑤(정답·오답 합쳐 셔플).
    """
    zips = _aihub_label_zips("29.", name_contains=("고등학교",))
    if not zips:
        raise FileNotFoundError("aihub_korean: no TL_/VL_ 고등학교 zips under 29.*")

    out: list[dict] = []
    skipped = 0
    for zpath in zips:
        n_before = len(out)
        for obj in _iter_aihub_json(zpath):
            if not _is_high_school(obj):
                skipped += 1
                continue
            by = _aihub_blocks_by_class(obj)
            # skip image-labelled passage classes
            passages = []
            for cn, texts in by.items():
                if "지문" in cn and "이미지" not in cn:
                    passages.extend(texts)
            questions = by.get("문항") or []
            if not questions:
                skipped += 1
                continue
            ans = by.get("정답") or []
            wrong = by.get("오답") or []
            bodies = _split_circled_choices(ans + wrong)
            if len(bodies) < 2:
                skipped += 1
                continue
            src_name = _as_str(
                (obj.get("source_data_info") or {}).get("source_data_name")
            ) or f"row{len(out)}"
            bodies = _shuffle_choice_bodies(bodies, src_name)
            row = {
                "question": "\n\n".join(passages + questions).strip(),
                "choices": bodies,
                "Category": "국어",
            }
            item = norm(
                row, "CSAT", "aihub_korean", len(out),
                choice_style="circled", domain="국어",
            )
            if item:
                out.append(item)
            else:
                skipped += 1
        print(f"[aihub_korean] {zpath.name}: +{len(out) - n_before}",
              file=sys.stderr)

    print(
        f"[aihub_korean] kept {len(out)} CSAT (skipped={skipped}, "
        f"zips={len(zips)})",
        file=sys.stderr,
    )
    if not out:
        raise RuntimeError("aihub_korean produced 0 rows")
    return out


def fetch_aihub_math() -> list[dict]:
    """AIHub 30 수학 풀이과정 → CSAT (고교 객관식만).

    school==고등학교. 2022 코드는 [10공수…]가 주류([12수]는 0건).
    정답+오답을 모아 셔플 후 ①~⑤ 복원. 주관식 zip 제외.
    """
    zips = _aihub_label_zips(
        "30.", name_contains=("고등학교", "객관식"),
    )
    if not zips:
        raise FileNotFoundError(
            "aihub_math: no TL_/VL_ 고등학교 객관식 zips under 30.*"
        )

    out: list[dict] = []
    skipped = 0
    for zpath in zips:
        n_before = len(out)
        for obj in _iter_aihub_json(zpath):
            if not _is_high_school(obj):
                skipped += 1
                continue
            by = _aihub_blocks_by_class(obj)
            q_parts = []
            for cn, texts in by.items():
                if cn.startswith("문항") and "이미지" not in cn:
                    q_parts.extend(texts)
            if not q_parts:
                skipped += 1
                continue
            ans, wrong = [], []
            for cn, texts in by.items():
                if cn.startswith("정답") and "이미지" not in cn:
                    ans.extend(texts)
                elif cn.startswith("오답") and "이미지" not in cn:
                    wrong.extend(texts)
            bodies = _split_circled_choices(ans + wrong)
            if len(bodies) < 2:
                skipped += 1
                continue
            src_name = _as_str(
                (obj.get("source_data_info") or {}).get("source_data_name")
            ) or f"row{len(out)}"
            bodies = _shuffle_choice_bodies(bodies, src_name)
            row = {
                "question": "\n".join(q_parts).strip(),
                "choices": bodies,
                "Category": "수학",
            }
            item = norm(
                row, "CSAT", "aihub_math", len(out),
                choice_style="circled", domain="수학",
            )
            if item:
                out.append(item)
            else:
                skipped += 1
        print(f"[aihub_math] {zpath.name}: +{len(out) - n_before}",
              file=sys.stderr)

    print(
        f"[aihub_math] kept {len(out)} CSAT HS-MCQ (skipped={skipped}, "
        f"zips={len(zips)}; full HS label pool≈1071 incl. 주관식)",
        file=sys.stderr,
    )
    if not out:
        raise RuntimeError("aihub_math produced 0 rows")
    return out


def fetch_aihub_concept() -> list[dict]:
    """AIHub 28 교과단계별 text_qa — 기본 풀에서 제외(opt-in only).

    내용이 고등학교 교과인데 형식이 튜터링 대화/개념 확인이라,
    29·30(CSAT MCQ)과 짝지으면 라벨이 '수능 여부'가 아니라
    '객관식 형식 유무'를 가르친다. DEFAULT_SOURCES / run_pipeline 에서
    빼 두었고, --sources 로 강제 넣을 때만 경고와 함께 수집한다.
    """
    print(
        "[aihub_concept] ⚠ 고교 교과 text_qa를 NONCSAT로 넣는 것은 "
        "형식 누수(MCQ vs open-QA) 위험이 큼. 명시적 --sources 일 때만 사용.",
        file=sys.stderr,
    )
    zips = _aihub_label_zips("28.", name_contains=("텍스트",))
    if not zips:
        raise FileNotFoundError(
            "aihub_concept: no TL_/VL_ *텍스트* zips under 28.*"
        )

    out: list[dict] = []
    skipped_mcq = 0
    skipped_other = 0
    subj_ctr: dict[str, int] = {}
    for zpath in zips:
        n_before = len(out)
        for obj in _iter_aihub_json(zpath):
            # 28 dump is HS-only text zips; still gate on school when present
            school = _as_str((obj.get("raw_data_info") or {}).get("school"))
            if school and school != "고등학교":
                skipped_other += 1
                continue
            ld = obj.get("learning_data_info")
            if not isinstance(ld, dict):
                skipped_other += 1
                continue
            if _as_str(ld.get("class_name")) != "텍스트":
                skipped_other += 1
                continue
            qa = _as_str(ld.get("text_qa"))
            if len(qa) < 8:
                skipped_other += 1
                continue
            if _MCQ_QA_PAT.search(qa):
                skipped_mcq += 1
                continue
            subj = _as_str((obj.get("raw_data_info") or {}).get("subject")) or "교과"
            subj_ctr[subj] = subj_ctr.get(subj, 0) + 1
            item = {
                "id": f"aihub_concept_{len(out):05d}",
                "text": qa,
                "gold": "NONCSAT",
                "source": "aihub_concept",
                "group": "aihub_concept",
                "domain": subj,
            }
            out.append(item)
        print(f"[aihub_concept] {zpath.name}: +{len(out) - n_before}",
              file=sys.stderr)

    print(
        f"[aihub_concept] kept {len(out)} open-QA "
        f"(mcq-dropped={skipped_mcq}, other-skipped={skipped_other})",
        file=sys.stderr,
    )
    print(f"[aihub_concept] subjects: {subj_ctr}", file=sys.stderr)
    if not out:
        raise RuntimeError("aihub_concept produced 0 rows")
    return out


# ---------------------------------------------------------- KICE CSAT years
KICE_CSAT_ROOT = ROOT / "data" / "csat"
KICE_YEARS = ("2021", "2022", "2025", "2026", "2027")


def fetch_kice_year(year: str) -> list[dict]:
    """Local KICE CSAT items from data/csat/{year}/items.jsonl → CSAT."""
    path = KICE_CSAT_ROOT / year / "items.jsonl"
    if not path.is_file():
        raise FileNotFoundError(
            f"kice_{year}: missing {path}. "
            f"Run: python train/prepare_kice_csat.py --years {year}"
        )
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = (row.get("text") or "").strip()
        if len(text) < 8:
            continue
        # drop placeholder-only rows if any
        if text.startswith("[PDF scan"):
            continue
        out.append({
            "id": row.get("id") or f"kice_{year}_{len(out):05d}",
            "text": text,
            "gold": "CSAT",
            "source": f"kice_{year}",
            "group": "kice_csat",
            "domain": row.get("domain") or year,
        })
    print(f"[kice_{year}] loaded {len(out)} from {path}", file=sys.stderr)
    if not out:
        raise RuntimeError(f"kice_{year} produced 0 rows")
    return out


def fetch_monk_session(session: str) -> list[dict]:
    """학평/모평 items from data/monk-cast/{session}/items.jsonl → CSAT."""
    path = ROOT / "data" / "monk-cast" / session / "items.jsonl"
    if not path.is_file():
        raise FileNotFoundError(
            f"monk-cast/{session}: missing {path}. "
            f"Run: python train/prepare_monk_cast.py --sessions {session}"
        )
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = (row.get("text") or "").strip()
        if len(text) < 8:
            continue
        src = str(row.get("source") or f"monk_{session}")
        out.append({
            "id": row.get("id") or f"{src}_{len(out):05d}",
            "text": text,
            "gold": "CSAT",
            "source": src,
            "group": row.get("group") or fold_group(src),
            "domain": row.get("domain") or session,
        })
    print(f"[monk/{session}] loaded {len(out)} from {path}", file=sys.stderr)
    if not out:
        raise RuntimeError(f"monk-cast/{session} produced 0 rows")
    return out


def fetch_kice_csat() -> list[dict]:
    """All prepared KICE years concatenated (shared --per-source if used)."""
    out: list[dict] = []
    for y in KICE_YEARS:
        path = KICE_CSAT_ROOT / y / "items.jsonl"
        if not path.is_file():
            print(f"[kice_csat] skip {y}: no items.jsonl", file=sys.stderr)
            continue
        try:
            out.extend(fetch_kice_year(y))
        except Exception as exc:
            print(f"[kice_csat] skip {y}: {exc}", file=sys.stderr)
    if not out:
        raise RuntimeError("kice_csat: no year items found under data/csat/")
    return out


# ---------------------------------------------------------- 검정고시 (고졸)
GED_ROOT = ROOT / "data" / "검정고시"
GED_YEARS = ("2025", "2026")


def fetch_geomjeonggosi_year(year: str) -> list[dict]:
    """Local 고졸 검정고시 items → NONCSAT."""
    path = GED_ROOT / year / "items.jsonl"
    if not path.is_file():
        raise FileNotFoundError(
            f"geomjeonggosi_{year}: missing {path}. "
            f"Run: python train/prepare_geomjeonggosi.py --years {year}"
        )
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = (row.get("text") or "").strip()
        if len(text) < 8:
            continue
        if text.startswith("[PDF scan"):
            continue
        out.append({
            "id": row.get("id") or f"ged_{year}_{len(out):05d}",
            "text": text,
            "gold": "NONCSAT",
            "source": f"geomjeonggosi_{year}",
            "group": "geomjeonggosi",
            "domain": row.get("domain") or year,
        })
    print(f"[geomjeonggosi_{year}] loaded {len(out)} from {path}", file=sys.stderr)
    if not out:
        raise RuntimeError(f"geomjeonggosi_{year} produced 0 rows")
    return out


def fetch_geomjeonggosi() -> list[dict]:
    """All prepared 검정고시 years concatenated."""
    out: list[dict] = []
    for y in GED_YEARS:
        path = GED_ROOT / y / "items.jsonl"
        if not path.is_file():
            print(f"[geomjeonggosi] skip {y}: no items.jsonl", file=sys.stderr)
            continue
        try:
            out.extend(fetch_geomjeonggosi_year(y))
        except Exception as exc:
            print(f"[geomjeonggosi] skip {y}: {exc}", file=sys.stderr)
    if not out:
        raise RuntimeError("geomjeonggosi: no year items under data/검정고시/")
    return out


# ---------------------------------------------------------- 공인회계사·세무사
CPA_ROOT = ROOT / "data" / "cpa"


def fetch_cpa() -> list[dict]:
    """Local CPA/세무사 items from data/cpa/items.jsonl → NONCSAT pro_license.

    Prepare first: ``python train/prepare_cpa.py``
    """
    path = CPA_ROOT / "items.jsonl"
    if not path.is_file():
        raise FileNotFoundError(
            f"cpa: missing {path}. Run: python train/prepare_cpa.py"
        )
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = (row.get("text") or "").strip()
        if len(text) < 20:
            continue
        src = str(row.get("source") or "cpa")
        item = {
            "id": row.get("id") or f"cpa_{len(out):05d}",
            "text": text[:12000],
            "gold": "NONCSAT",
            "source": src,
            "group": row.get("group") or (
                "cpa1" if src.startswith("cpa1") else "cpa2"
            ),
            "domain": row.get("domain") or "cpa",
            "slot": "pro_license",
        }
        if row.get("pdf"):
            item["note"] = f"from {Path(row['pdf']).name}"
        out.append(item)
    print(f"[cpa] loaded {len(out)} from {path}", file=sys.stderr)
    if not out:
        raise RuntimeError("cpa produced 0 rows")
    return out


# ---------------------------------------------------------- 산인공 OpenAPI
SANINGONG_BASE = "https://apis.data.go.kr/B490007/openQst"
SANINGONG_CACHE = ROOT / "data" / "saningong_cache"


def _datago_key() -> str | None:
    for k in ("DATAGO_KEY", "DATA_GO_KR_SERVICE_KEY", "DATA_GO_KR_KEY"):
        v = os.environ.get(k)
        if v and v.strip():
            return v.strip()
    return None


def _strip_html(text: str) -> str:
    s = re.sub(r"(?is)<script[^>]*>.*?</script>", " ", text)
    s = re.sub(r"(?is)<style[^>]*>.*?</style>", " ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html_lib.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def _http_get_json(url: str, params: dict[str, Any], *, timeout: int = 60) -> dict:
    # data.go.kr keys are often already URL-encoded; pass as query as-is via quote
    q = urllib.parse.urlencode(params, safe="%")
    full = f"{url}?{q}"
    req = urllib.request.Request(full, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8"))


def _saningong_items(payload: dict) -> list[dict]:
    """Normalize data.go.kr JSON envelope → list of item dicts."""
    body = payload.get("body")
    if body is None and isinstance(payload.get("response"), dict):
        body = (payload["response"] or {}).get("body")
    if not isinstance(body, dict):
        # some gateways put items at top level
        body = payload if isinstance(payload.get("items"), (dict, list)) else {}
    items = body.get("items")
    if items is None:
        return []
    if isinstance(items, dict):
        item = items.get("item", items)
    else:
        item = items
    if isinstance(item, list):
        return [x for x in item if isinstance(x, dict)]
    if isinstance(item, dict):
        return [item]
    return []


def _saningong_header_ok(payload: dict) -> tuple[bool, str]:
    header = payload.get("header")
    if header is None and isinstance(payload.get("response"), dict):
        header = (payload["response"] or {}).get("header")
    if not isinstance(header, dict):
        return True, ""
    code = str(header.get("resultCode", "00"))
    msg = str(header.get("resultMsg", ""))
    return code in ("00", "0", "200"), f"{code} {msg}".strip()


def _pdf_text_from_bytes(data: bytes) -> str:
    try:
        from pypdf import PdfReader
        import io
        reader = PdfReader(io.BytesIO(data))
        parts = []
        for page in reader.pages[:30]:
            t = page.extract_text() or ""
            if t.strip():
                parts.append(t.strip())
        return "\n".join(parts).strip()
    except Exception:
        return ""


def _download_bytes(url: str, *, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "csatgate/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _saningong_detail_body(payload: dict) -> dict:
    body = payload.get("body")
    if body is None and isinstance(payload.get("response"), dict):
        body = (payload["response"] or {}).get("body")
    return body if isinstance(body, dict) else {}


def _saningong_file_entries(body: dict) -> list[dict]:
    """Detail JSON uses body.fileList[{fileNm,fileSn,fileUrl}], not top-level fields."""
    out: list[dict] = []
    fl = body.get("fileList")
    if isinstance(fl, list):
        out.extend(x for x in fl if isinstance(x, dict))
    # legacy flat fields
    if body.get("fileUrl"):
        out.append(body)
    return out


def _fetch_saningong_detail(
    key: str, artl: str, qualgb: str, cache_dir: Path, *, force: bool = False,
) -> dict | None:
    detail_path = cache_dir / f"detail_{artl}.json"
    if detail_path.is_file() and not force:
        try:
            return json.loads(detail_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    try:
        payload = _http_get_json(
            f"{SANINGONG_BASE}/getOpenQst",
            {
                "serviceKey": key,
                "dataFormat": "json",
                "qualgbCd": qualgb,
                "artlSeq": artl,
            },
        )
        detail_path.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8",
        )
        time.sleep(0.05)
        return payload
    except Exception as exc:
        print(f"[saningong] detail skip {artl}: {exc}", file=sys.stderr)
        return None


def _saningong_pdf_text(
    artl: str,
    body: dict,
    cache_dir: Path,
    *,
    key: str | None,
    qualgb: str,
) -> tuple[str, int, int]:
    """Download/extract PDFs from fileList. Returns (text, pdf_ok, pdf_skip)."""
    pdf_text = ""
    pdf_ok = pdf_skip = 0
    files = _saningong_file_entries(body)
    if not files:
        return "", 0, 0

    # fileUrl tokens expire (~1h). Refresh detail once if download fails.
    refreshed = False
    for fi, fmeta in enumerate(files):
        fname = _as_str(fmeta.get("fileNm")).lower()
        furl = _as_str(fmeta.get("fileUrl"))
        fsn = _as_str(fmeta.get("fileSn") or fi)
        if not fname and not furl:
            continue
        if fname.endswith((".hwp", ".hwpx", ".zip", ".jpg", ".jpeg", ".png")):
            pdf_skip += 1
            continue
        if fname and not fname.endswith(".pdf"):
            pdf_skip += 1
            continue
        pdf_cache = cache_dir / f"file_{artl}_{fsn}.pdf"
        try:
            if pdf_cache.is_file() and pdf_cache.stat().st_size > 100:
                data = pdf_cache.read_bytes()
            else:
                if not furl:
                    pdf_skip += 1
                    continue
                try:
                    data = _download_bytes(furl)
                except Exception:
                    if key and not refreshed:
                        fresh = _fetch_saningong_detail(
                            key, artl, qualgb, cache_dir, force=True,
                        )
                        refreshed = True
                        if fresh:
                            body = _saningong_detail_body(fresh)
                            # restart with fresh URLs
                            return _saningong_pdf_text(
                                artl, body, cache_dir, key=None, qualgb=qualgb,
                            )
                    raise
                pdf_cache.write_bytes(data)
            extracted = _pdf_text_from_bytes(data)
            if len(extracted) > len(pdf_text):
                pdf_text = extracted
            if extracted:
                pdf_ok += 1
            else:
                pdf_skip += 1  # image-only / empty PDF
        except Exception as exc:
            print(f"[saningong] pdf skip {artl}/{fname or fsn}: {exc}",
                  file=sys.stderr)
            pdf_skip += 1
    return pdf_text, pdf_ok, pdf_skip


def fetch_saningong() -> list[dict]:
    """산인공 국가자격 공개문제 OpenAPI → NONCSAT (CSAT-negative 주력).

    data.go.kr B490007/openQst:
      getOpenQstList → getOpenQst(상세) → body.fileList PDF 텍스트
    필요: export DATAGO_KEY=...(디코딩 키)
    캐시: data/saningong_cache/
      SANINGONG_REFRESH=1  → 목록·상세·PDF 다시
      SANINGONG_ENRICH_PDF=1 → 기존 detail_*.json 재사용, PDF만 보강
    """
    cache_dir = SANINGONG_CACHE
    cache_dir.mkdir(parents=True, exist_ok=True)
    pool_path = cache_dir / "items.jsonl"

    refresh = os.environ.get("SANINGONG_REFRESH", "").strip() in ("1", "true", "yes")
    enrich = os.environ.get("SANINGONG_ENRICH_PDF", "").strip() in ("1", "true", "yes")

    if pool_path.is_file() and not refresh and not enrich:
        cached: list[dict] = []
        for line in pool_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cached.append(json.loads(line))
        if cached:
            print(f"[saningong] cache hit {len(cached)} from {pool_path}",
                  file=sys.stderr)
            return cached

    key = _datago_key()
    detail_files = sorted(cache_dir.glob("detail_*.json"))

    # PDF 보강: 이미 받아 둔 detail JSON만으로 재조립 (목록 API 불필요)
    if enrich and detail_files and not refresh:
        if not key:
            print("[saningong] ENRICH_PDF: DATAGO_KEY 없으면 만료 URL 재발급 불가 "
                  "(캐시된 pdf만 사용)", file=sys.stderr)
        out: list[dict] = []
        pdf_ok = pdf_skip = 0
        for detail_path in detail_files:
            try:
                detail_payload = json.loads(
                    detail_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            body = _saningong_detail_body(detail_payload)
            if not body:
                continue
            artl = _as_str(body.get("artlSeq")) or detail_path.stem.replace(
                "detail_", "")
            qual = _as_str(body.get("qualgbCd")) or "T"
            title = _as_str(body.get("title"))
            jm = _as_str(body.get("jmNm"))
            series = _as_str(body.get("seriesNm"))
            contents = _strip_html(_as_str(body.get("contents")))
            pdf_text, ok, skip = _saningong_pdf_text(
                artl, body, cache_dir, key=key, qualgb=qual or "T",
            )
            pdf_ok += ok
            pdf_skip += skip
            parts = []
            meta = " / ".join(
                x for x in (jm, series, "국가기술자격 공개문제") if x)
            if meta:
                parts.append(meta)
            if title:
                parts.append(title)
            if pdf_text and len(pdf_text) >= 40:
                parts.append(pdf_text[:6000])
            elif contents and len(contents) >= 20:
                parts.append(contents[:4000])
            text = "\n\n".join(parts).strip()
            if len(text) < 12:
                continue
            out.append({
                "id": f"saningong_{artl}",
                "text": text,
                "gold": "NONCSAT",
                "source": "saningong",
                "group": "saningong",
                "domain": jm or series or "국가기술자격",
            })
        write_jsonl(pool_path, out)
        print(
            f"[saningong] enrich kept {len(out)} "
            f"(pdf_ok={pdf_ok}, pdf_skip={pdf_skip}) → {pool_path}",
            file=sys.stderr,
        )
        if not out:
            raise RuntimeError("saningong enrich produced 0 rows")
        return out

    if not key:
        raise RuntimeError(
            "saningong: DATAGO_KEY 없음.\n"
            "  1) https://www.data.go.kr/data/15075141/openapi.do 활용신청(자동승인)\n"
            "  2) export DATAGO_KEY='(디코딩된 일반 인증키)'\n"
            "  3) 다시 build_dataset 실행 (결과는 data/saningong_cache/ 에 캐시)"
        )

    max_items = int(os.environ.get("SANINGONG_MAX", "400"))
    qualgb = os.environ.get("SANINGONG_QUALGB", "T")  # 국가기술자격
    # API 930: 한 페이지당 최대 50
    page_size = min(50, max(1, max_items))

    # --- list ---
    listed: list[dict] = []
    page = 1
    total = None
    while len(listed) < max_items:
        try:
            payload = _http_get_json(
                f"{SANINGONG_BASE}/getOpenQstList",
                {
                    "serviceKey": key,
                    "numOfRows": page_size,
                    "pageNo": page,
                    "dataFormat": "json",
                    "qualgbCd": qualgb,
                },
            )
        except Exception as exc:
            raise RuntimeError(f"saningong list failed page={page}: {exc}") from exc
        ok, msg = _saningong_header_ok(payload)
        if not ok:
            raise RuntimeError(f"saningong list error: {msg}")
        body = payload.get("body") or (payload.get("response") or {}).get("body") or {}
        if total is None:
            try:
                total = int(body.get("totalCount") or 0)
            except (TypeError, ValueError):
                total = 0
            print(f"[saningong] list totalCount={total} qualgbCd={qualgb}",
                  file=sys.stderr)
        batch = _saningong_items(payload)
        if not batch:
            break
        listed.extend(batch)
        print(f"[saningong] list page {page}: +{len(batch)} (cum={len(listed)})",
              file=sys.stderr)
        if total and page * page_size >= total:
            break
        if len(batch) < page_size:
            break
        page += 1
        time.sleep(0.05)

    # dedupe by artlSeq
    seen: set[str] = set()
    uniq: list[dict] = []
    for row in listed:
        aid = str(row.get("artlSeq", "")).strip()
        if not aid or aid in seen:
            continue
        seen.add(aid)
        uniq.append(row)
    uniq = uniq[:max_items]

    out = []
    pdf_ok = pdf_skip = 0
    for i, row in enumerate(uniq):
        artl = str(row.get("artlSeq", "")).strip()
        qual = str(row.get("qualgbCd") or qualgb).strip() or qualgb
        detail_payload = _fetch_saningong_detail(
            key, artl, qual, cache_dir, force=refresh,
        )
        if not detail_payload:
            continue
        ok, msg = _saningong_header_ok(detail_payload)
        if not ok:
            print(f"[saningong] detail err {artl}: {msg}", file=sys.stderr)
            continue

        body = _saningong_detail_body(detail_payload)
        if not body:
            continue

        title = _as_str(body.get("title") or row.get("title"))
        jm = _as_str(body.get("jmNm") or row.get("jmNm"))
        series = _as_str(body.get("seriesNm") or row.get("seriesNm"))
        contents = _strip_html(_as_str(body.get("contents")))
        pdf_text, ok_n, skip_n = _saningong_pdf_text(
            artl, body, cache_dir, key=key, qualgb=qual,
        )
        pdf_ok += ok_n
        pdf_skip += skip_n

        parts = []
        meta = " / ".join(x for x in (jm, series, "국가기술자격 공개문제") if x)
        if meta:
            parts.append(meta)
        if title:
            parts.append(title)
        if pdf_text and len(pdf_text) >= 40:
            parts.append(pdf_text[:6000])
        elif contents and len(contents) >= 20:
            parts.append(contents[:4000])
        text = "\n\n".join(parts).strip()
        if len(text) < 12:
            continue
        out.append({
            "id": f"saningong_{artl}",
            "text": text,
            "gold": "NONCSAT",
            "source": "saningong",
            "group": "saningong",
            "domain": jm or series or "국가기술자격",
        })
        if (i + 1) % 50 == 0:
            print(f"[saningong] progress {i + 1}/{len(uniq)} kept={len(out)} "
                  f"pdf_ok={pdf_ok}", file=sys.stderr)

    write_jsonl(pool_path, out)
    print(
        f"[saningong] kept {len(out)} NONCSAT "
        f"(listed={len(uniq)}, pdf_ok={pdf_ok}, pdf_skip={pdf_skip}) "
        f"→ {pool_path}",
        file=sys.stderr,
    )
    if not out:
        raise RuntimeError(
            "saningong produced 0 rows — check DATAGO_KEY / API quota / PDF extract"
        )
    return out


# ---------------------------------------------------------------------------
# HF / local inventory (what we discussed vs what we wire):
#
# CSAT
#   ✅ HAERAE-HUB/csatqa              → csatqa
#   ✅ HAERAE-HUB/HAE_RAE_BENCH_1.1   → hae_rae_* (config별 상한, group=hae_rae)
#   ✅ AIHub 29 국어 지문형            → aihub_korean (고교 TL/VL)
#   ✅ AIHub 30 수학 풀이과정          → aihub_math (고교 객관식; 수능수학 공백 해소)
#   ✅ 평가원 수능 PDF                  → kice_2021..2027 / kice_csat
#   ❌ ChuGyouk/CSAT-Math-Test          (주관식 변환·라이선스 — 표면 피처에 부적합)
#   ❌ Marker-Inc Korean-SAT leaderboard (데이터 미공개)
#
# NONCSAT
#   ✅ 산인공 OpenAPI (data.go.kr)    → saningong  ★ CSAT-negative 우선
#   ✅ HAERAE-HUB/KMMLU               → kmmlu (EXCLUDE 목록, fail-open)
#   ✅ HAERAE-HUB/KMMLU Accounting+Taxation → kmmlu_cpa (CPA·세무사 대리)
#   ✅ data/cpa PDF (회계사1차·세무/회계2차) → cpa  (prepare_cpa.py)
#   ✅ LGAI-EXAONE/KMMLU-Pro          → kmmlu_pro
#   ✅ LGAI-EXAONE/KMMLU-Redux        → kmmlu_redux (gated — HF에서 수락 필요)
#   ✅ kikikara/Korean-civil-service* → gongmuwon
#   ❌ 고졸 검정고시                   → geomjeonggosi_* (AMBIGUOUS — 기본 off)
#   ❌ EBS 연계교재 / 한능검           → 미수집, AMBIGUOUS
#   ❌ AIHub 28 교과단계별             → aihub_concept (opt-in only;
#      고교 내용 + 튜터링 형식 → 29/30 CSAT과 짝지으면 형식 누수)
#   ◐ train/seeds/casual.jsonl        → casual (합성 시드, 기본 off)
#   ◐ train/seeds/csat_synthetic.jsonl → csat_synthetic (수능형 창작, CSAT)
# CSAT (추가)
#   ✅ 2026-09 평가원 모평             → mopyeong_2026_09 (pool)
#   ✅ 2026-10 학평                    → hakpyeong_2026_10 (dev holdout, 기본 pool off)
# ---------------------------------------------------------------------------
SOURCES = {
    "csatqa": fetch_csatqa,
    # per-config keys → each gets its own --per-source sample
    "hae_rae_csat_law": lambda: fetch_hae_rae_cfg("csat_law"),
    "hae_rae_csat_socio": lambda: fetch_hae_rae_cfg("csat_socio"),
    "hae_rae_csat_geo": lambda: fetch_hae_rae_cfg("csat_geo"),
    "hae_rae_reading_comprehension": lambda: fetch_hae_rae_cfg(
        "reading_comprehension"),
    "hae_rae": fetch_hae_rae_csat,  # legacy: all configs, shared budget
    "kice_csat": fetch_kice_csat,  # all prepared years (shared budget)
    "kice_2021": lambda: fetch_kice_year("2021"),
    "kice_2022": lambda: fetch_kice_year("2022"),
    "kice_2025": lambda: fetch_kice_year("2025"),
    "kice_2026": lambda: fetch_kice_year("2026"),
    "kice_2027": lambda: fetch_kice_year("2027"),
    "mopyeong_2026_09": lambda: fetch_monk_session("26-09"),
    "hakpyeong_2026_10": lambda: fetch_monk_session("26-10"),  # dev holdout
    "aihub_korean": fetch_aihub_korean,
    "aihub_math": fetch_aihub_math,
    "aihub_concept": fetch_aihub_concept,  # NOT in DEFAULT — format confound
    "saningong": fetch_saningong,  # 산인공 공개문제 API (NONCSAT 우선)
    "geomjeonggosi": fetch_geomjeonggosi,  # 고졸 검정고시 (shared budget)
    "geomjeonggosi_2025": lambda: fetch_geomjeonggosi_year("2025"),
    "geomjeonggosi_2026": lambda: fetch_geomjeonggosi_year("2026"),
    "kmmlu": fetch_kmmlu,  # body + EXCLUDE list
    "kmmlu_cpa": fetch_kmmlu_cpa,  # Accounting + Taxation only
    "cpa": fetch_cpa,  # 공인회계사·세무사 로컬 PDF
    "kmmlu_pro": fetch_kmmlu_pro,
    "kmmlu_redux": fetch_kmmlu_redux,
    "csat_synthetic": fetch_csat_synthetic,
    "gongmuwon": fetch_gongmuwon,
    "casual": fetch_casual,  # optional: --sources ...,casual
}

HAE_RAE_SOURCE_KEYS = (
    "hae_rae_csat_law,hae_rae_csat_socio,"
    "hae_rae_csat_geo,hae_rae_reading_comprehension"
)

# casual / aihub_concept / geomjeonggosi 는 기본 off
# (합성·형식 누수·AMBIGUOUS). 라벨 정의: docs/LABEL_BOUNDARY.md
# saningong 은 DATAGO_KEY 없으면 스킵. kice_* 는 로컬 items.jsonl.
# kice_2027 은 eval/devset holdout — 기본 pool 에 넣지 않음.
# 실사용 기본: 로컬 CSAT + NONCSAT 다양성(각 150은 --cap 으로).
# 학평 26-10 / kice_2027 은 holdout. kmmlu_redux 는 HF gated(토큰 필요).
DEFAULT_SOURCES = (
    f"kice_2021,kice_2022,kice_2025,kice_2026,"
    f"mopyeong_2026_09,"
    f"saningong,cpa,kmmlu,kmmlu_redux,gongmuwon"
)


# ------------------------------------------------------------------- io
def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def _balance_labels(
    items: list[dict], max_ratio: float, rng: random.Random,
) -> list[dict]:
    """Downsample the majority gold class so maj/min <= max_ratio."""
    if max_ratio <= 0 or not items:
        return items
    csat = [it for it in items if it.get("gold") == "CSAT"]
    non = [it for it in items if it.get("gold") != "CSAT"]
    n_csat, n_non = len(csat), len(non)
    if min(n_csat, n_non) == 0:
        return items
    if n_non > n_csat * max_ratio:
        keep = max(1, int(n_csat * max_ratio))
        non = rng.sample(non, keep) if keep < n_non else non
        print(
            f"[balance] NONCSAT {n_non} → {len(non)} "
            f"(max_ratio={max_ratio} vs CSAT {n_csat})",
            file=sys.stderr,
        )
    elif n_csat > n_non * max_ratio:
        keep = max(1, int(n_non * max_ratio))
        csat = rng.sample(csat, keep) if keep < n_csat else csat
        print(
            f"[balance] CSAT {n_csat} → {len(csat)} "
            f"(max_ratio={max_ratio} vs NONCSAT {n_non})",
            file=sys.stderr,
        )
    out = csat + non
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a labelled CSAT/NONCSAT pool")
    ap.add_argument("--out", default=str(ROOT / "data" / "pool.jsonl"))
    ap.add_argument("--per-source", type=int, default=400,
                    help="max items kept per source after shuffle (0 = all)")
    ap.add_argument(
        "--cap", action="append", default=[],
        help="per-source override, e.g. --cap kmmlu=150 (repeatable)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sources", default=DEFAULT_SOURCES,
                    help="comma list: " + ",".join(SOURCES))
    ap.add_argument(
        "--max-label-ratio", type=float, default=3.0,
        help="after per-source sample, downsample majority gold so "
             "maj/min <= this (0 = disable). Default 3.0.",
    )
    ap.add_argument(
        "--append", action="store_true",
        help="merge into existing --out by id (do not wipe the file)",
    )
    args = ap.parse_args()

    caps: dict[str, int] = {}
    for spec in args.cap or []:
        if "=" not in spec:
            ap.error(f"--cap expects NAME=N, got {spec!r}")
        k, v = spec.split("=", 1)
        k, v = k.strip(), v.strip()
        if k not in SOURCES:
            ap.error(f"unknown --cap source {k!r}")
        caps[k] = int(v)

    rng = random.Random(args.seed)
    wanted = [s.strip() for s in args.sources.split(",") if s.strip()]
    for name in wanted:
        if name not in SOURCES:
            ap.error(f"unknown source {name!r}; choose from {list(SOURCES)}")

    collected: list[dict] = []
    # declared vs realized — one row per requested source
    report: list[dict[str, Any]] = []
    for name in wanted:
        print(f"\n== {name} ==", file=sys.stderr)
        status = "ok"
        err = ""
        items: list[dict] = []
        try:
            items = SOURCES[name]()
        except Exception as exc:
            status = "error"
            err = f"{type(exc).__name__}: {exc}"
            print(f"건너뜀: {name} — {err}", file=sys.stderr)
            report.append({
                "source": name, "status": status, "raw": 0, "kept": 0,
                "error": err,
            })
            continue
        before = len(items)
        if before == 0:
            status = "empty"
            print(
                f"⚠ {name}: fetch returned 0 rows (no exception) — "
                f"조용한 실패로 풀에서 빠집니다.",
                file=sys.stderr,
            )
            report.append({
                "source": name, "status": status, "raw": 0, "kept": 0,
                "error": "empty return",
            })
            continue
        lim = caps.get(name, args.per_source)
        items = _sample(items, lim, rng)
        print(
            f"{name}: kept {len(items)} / {before} (cap={lim})",
            file=sys.stderr,
        )
        report.append({
            "source": name, "status": status, "raw": before,
            "kept": len(items), "error": "",
        })
        collected.extend(items)

    # drop eval holdouts (kice_2027 + saningong IDs listed for devset)
    holdout_ids: set[str] = set()
    holdout_path = ROOT / "data" / "holdouts" / "dev_saningong_ids.json"
    if holdout_path.is_file():
        try:
            meta = json.loads(holdout_path.read_text(encoding="utf-8"))
            holdout_ids = {str(x) for x in meta.get("saningong_dev_ids") or []}
        except (json.JSONDecodeError, OSError) as exc:
            print(f"holdout file unreadable: {exc}", file=sys.stderr)
    before_h = len(collected)
    collected = [
        it for it in collected
        if str(it.get("source")) not in {"kice_2027", "hakpyeong_2026_10"}
        and not str(it.get("source", "")).startswith("hakpyeong_")
        and str(it.get("id") or "") not in holdout_ids
    ]
    dropped_h = before_h - len(collected)
    if dropped_h:
        print(
            f"[holdout] dropped {dropped_h} rows "
            f"(kice_2027 / hakpyeong_* / {len(holdout_ids)} saningong ids)",
            file=sys.stderr,
        )

    # dedupe by text prefix hash (keep first occurrence)
    seen: set[str] = set()
    unique: list[dict] = []
    for it in collected:
        fp = _fingerprint(it["text"])
        if fp in seen:
            continue
        seen.add(fp)
        unique.append(it)

    unique = _balance_labels(unique, args.max_label_ratio, rng)

    out = Path(args.out)
    if args.append and out.is_file():
        existing = [
            json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        have = {r.get("id") for r in existing}
        added = [r for r in unique if r.get("id") not in have]
        # also skip text-fingerprint dups against existing
        have_fp = {_fingerprint(r.get("text") or "") for r in existing}
        added = [r for r in added if _fingerprint(r.get("text") or "") not in have_fp]
        merged = existing + added
        write_jsonl(out, merged)
        print(
            f"[append] +{len(added)} → {out} (was {len(existing)}, now {len(merged)})",
            file=sys.stderr,
        )
        unique = merged
    else:
        write_jsonl(out, unique)

    n_csat = sum(1 for it in unique if it["gold"] == "CSAT")
    n_non = len(unique) - n_csat
    by_src: dict[str, int] = {}
    for it in unique:
        by_src[it["source"]] = by_src.get(it["source"], 0) + 1
    csat_sources = sorted({it["source"] for it in unique if it["gold"] == "CSAT"})
    non_sources = sorted({it["source"] for it in unique if it["gold"] == "NONCSAT"})
    by_group: dict[str, int] = {}
    for it in unique:
        g = it.get("group") or fold_group(it["source"])
        by_group[g] = by_group.get(g, 0) + 1

    print("\n======== source report (declared → realized) ========",
          file=sys.stderr)
    print(f"{'source':32} {'status':8} {'raw':>7} {'kept':>7}  note",
          file=sys.stderr)
    realized = 0
    for row in report:
        note = row["error"][:60] if row["error"] else ""
        print(
            f"{row['source']:32} {row['status']:8} "
            f"{row['raw']:7d} {row['kept']:7d}  {note}",
            file=sys.stderr,
        )
        if row["kept"] > 0:
            realized += 1
    print(
        f"realized {realized}/{len(wanted)} requested sources "
        f"(pool rows use gold=CSAT|NONCSAT, not 'label')",
        file=sys.stderr,
    )

    print(f"\nwrote {len(unique)} items → {out}", file=sys.stderr)
    print(f"CSAT {n_csat} / NONCSAT {n_non}", file=sys.stderr)
    if min(n_csat, n_non) > 0:
        ratio = max(n_csat, n_non) / min(n_csat, n_non)
        print(f"label ratio maj/min = {ratio:.2f}", file=sys.stderr)
        if ratio > 5.0:
            print(
                "⚠ 라벨 비가 5:1을 넘습니다. --per-source 를 낮추거나 "
                "--max-label-ratio 를 쓰세요. EXCLUDE만으로는 부족할 수 있습니다.",
                file=sys.stderr,
            )
    print(f"by source: {by_src}", file=sys.stderr)
    print(f"by group:  {by_group}", file=sys.stderr)
    print(f"CSAT sources ({len(csat_sources)}): {csat_sources}", file=sys.stderr)
    print(f"NONCSAT sources ({len(non_sources)}): {non_sources}", file=sys.stderr)
    missing = [r["source"] for r in report if r["kept"] == 0]
    if missing:
        print(f"⚠ zero-kept sources: {missing}", file=sys.stderr)
    if len(csat_sources) < 2 or len(non_sources) < 2:
        print(
            "⚠ 라벨당 출처가 2개 미만이면 group-CV가 불균형으로 스킵됩니다. "
            "hae_rae / kmmlu_redux / casual 등을 추가하세요.",
            file=sys.stderr,
        )
    print(
        "NOTE: raw HF dumps are NOT written into the submission tree; "
        "only this normalised JSONL (and later weights) belong in the repo workflow.",
        file=sys.stderr,
    )
    if not unique:
        raise SystemExit(
            "pool is empty — fix source access (csatqa raw json / HF login for "
            "kmmlu_pro) before training. Aborting so the pipeline does not "
            "fine-tune on the 39-item seed alone."
        )
    if n_csat == 0 or n_non == 0:
        raise SystemExit(
            f"pool missing a class (CSAT {n_csat} / NONCSAT {n_non}). "
            "kmmlu_pro(또는 다른 NONCSAT 출처) 접근을 고친 뒤 다시 수집하세요. "
            "이 상태로는 학습을 진행하지 않습니다."
        )


if __name__ == "__main__":
    main()
