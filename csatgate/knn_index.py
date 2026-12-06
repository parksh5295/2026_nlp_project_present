"""kNN proximity to CSAT vs NONCSAT corpora (evidence strategy).

Default backend: char TF-IDF + cosine (no extra downloads). Optional dense
embeddings can replace `embed_fn` later (bge-m3 / KURE).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parent.parent


def _norm_texts(texts: list[str]) -> list[str]:
    from .textnorm import normalize_input
    return [normalize_input(t) for t in texts]


@dataclass
class KnnScores:
    csat_sim: float | None
    non_sim: float | None
    csat_neighbor_id: str | None = None
    non_neighbor_id: str | None = None

    @property
    def margin(self) -> float | None:
        if self.csat_sim is None or self.non_sim is None:
            return None
        return self.csat_sim - self.non_sim


class KnnIndex:
    """Two-sided nearest-neighbor index over labelled corpora."""

    def __init__(self):
        self._vec = None
        self._csat_X = None
        self._non_X = None
        self._csat_ids: list[str] = []
        self._non_ids: list[str] = []
        self.ready = False

    def fit(self, csat_texts: list[str], csat_ids: list[str],
            non_texts: list[str], non_ids: list[str],
            *, max_features: int = 40_000) -> "KnnIndex":
        if not csat_texts or not non_texts:
            self.ready = False
            return self
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        all_texts = _norm_texts(list(csat_texts) + list(non_texts))
        self._vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4),
            min_df=1, sublinear_tf=True, max_features=max_features,
        )
        X = normalize(self._vec.fit_transform(all_texts))
        n_c = len(csat_texts)
        self._csat_X = X[:n_c]
        self._non_X = X[n_c:]
        self._csat_ids = list(csat_ids)
        self._non_ids = list(non_ids)
        self.ready = True
        return self

    def query(self, text: str, k: int = 1) -> KnnScores:
        if not self.ready or self._vec is None:
            return KnnScores(None, None)
        from sklearn.preprocessing import normalize

        from .textnorm import normalize_input
        q = normalize(self._vec.transform([normalize_input(text)]))
        csat_sims = (q @ self._csat_X.T).toarray().ravel()
        non_sims = (q @ self._non_X.T).toarray().ravel()
        i_c = int(csat_sims.argmax())
        i_n = int(non_sims.argmax())
        return KnnScores(
            csat_sim=float(csat_sims[i_c]),
            non_sim=float(non_sims[i_n]),
            csat_neighbor_id=self._csat_ids[i_c] if self._csat_ids else None,
            non_neighbor_id=self._non_ids[i_n] if self._non_ids else None,
        )


# Files whose items must NEVER enter the kNN index (evaluation / training
# leakage). frozen_eval is held out; train_sample items would self-match
# during stacker fit. Both fit and serve call build_default_index, so the
# same exclusion applies everywhere.
EXCLUDE_FILES = (
    "data/frozen_eval.jsonl",
    "data/frozen_only_txt.jsonl",
    "data/train_sample_300.jsonl",
    "data/train_sample_fit_v9.jsonl",
)


def _norm_key(text: str) -> str:
    from .textnorm import normalize_input
    return normalize_input(text or "").strip()[:60]


def excluded_ids_and_keys() -> tuple[set[str], set[str]]:
    """IDs and 60-char normalized text keys of held-out / train-sample items."""
    ids: set[str] = set()
    keys: set[str] = set()
    for rel in EXCLUDE_FILES:
        p = ROOT / rel
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("id") is not None:
                ids.add(str(row["id"]))
            k = _norm_key(row.get("text") or "")
            if len(k) >= 8:
                keys.add(k)
    return ids, keys


def _load_jsonl_side(paths: list[Path], gold: str,
                     limit: int,
                     exclude: tuple[set[str], set[str]] | None = None,
                     ) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    ids: list[str] = []
    ex_ids, ex_keys = exclude or (set(), set())
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("gold") != gold:
                continue
            from .textnorm import normalize_input
            t = normalize_input(row.get("text") or "").strip()
            if len(t) < 8:
                continue
            rid = str(row.get("id") or f"{gold}_{len(ids)}")
            if rid in ex_ids or _norm_key(t) in ex_keys:
                continue
            texts.append(t)
            ids.append(rid)
            if len(texts) >= limit:
                return texts, ids
    return texts, ids


def build_default_index(
    *,
    pool: Path | None = None,
    # 2027 is held out for eval/devset — never index it here.
    csat_years: tuple[str, ...] = ("2021", "2022", "2025", "2026"),
    per_side: int = 400,
) -> KnnIndex:
    """Build from pool.jsonl and/or local KICE / 검정고시 items."""
    paths: list[Path] = []
    pool = pool or (ROOT / "data" / "pool.jsonl")
    if pool.is_file():
        paths.append(pool)
    for y in csat_years:
        p = ROOT / "data" / "csat" / y / "items.jsonl"
        if p.is_file():
            paths.append(p)
    # 검정고시 = AMBIGUOUS (docs/LABEL_BOUNDARY.md) — kNN NONCSAT 쪽에 넣지 않음.
    # saningong cache items are NONCSAT
    san = ROOT / "data" / "saningong_cache" / "items.jsonl"
    if san.is_file():
        paths.append(san)
    # NEVER index eval/devset.jsonl here — that leaks into evidence scores.

    exclude = excluded_ids_and_keys()
    csat_t, csat_i = _load_jsonl_side(paths, "CSAT", per_side, exclude)
    non_t, non_i = _load_jsonl_side(paths, "NONCSAT", per_side, exclude)
    import sys
    print(
        f"[knn] exclusion: {len(exclude[0])} ids, {len(exclude[1])} text keys "
        f"(frozen_eval / train_sample never indexed)",
        file=sys.stderr,
    )
    # KICE items may not carry gold in older dumps — treat as CSAT if source kice_
    if len(csat_t) < 20:
        for y in csat_years:
            p = ROOT / "data" / "csat" / y / "items.jsonl"
            if not p.is_file():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                from .textnorm import normalize_input
                row = json.loads(line)
                t = normalize_input(row.get("text") or "").strip()
                if len(t) < 8:
                    continue
                if str(row.get("id") or "") in exclude[0] or _norm_key(t) in exclude[1]:
                    continue
                csat_t.append(t)
                csat_i.append(str(row.get("id") or f"kice_{len(csat_i)}"))
                if len(csat_t) >= per_side:
                    break
            if len(csat_t) >= per_side:
                break
    # (검정고시 fallback 제거 — AMBIGUOUS, NONCSAT kNN에 넣지 않음)

    idx = KnnIndex().fit(csat_t, csat_i, non_t, non_i)
    idx.n_csat = len(csat_t)  # type: ignore[attr-defined]
    idx.n_non = len(non_t)  # type: ignore[attr-defined]
    if len(csat_t) < 50 or len(non_t) < 50:
        import sys
        print(
            f"[knn] WARNING: small corpus csat={len(csat_t)} non={len(non_t)} "
            f"(need pool/csat/saningong — scores are not measurements yet)",
            file=sys.stderr,
        )
    return idx


_DEFAULT: KnnIndex | None = None


def get_default_index(*, rebuild: bool = False) -> KnnIndex:
    global _DEFAULT
    if rebuild or _DEFAULT is None:
        try:
            _DEFAULT = build_default_index()
        except Exception:
            _DEFAULT = KnnIndex()
            _DEFAULT.n_csat = 0  # type: ignore[attr-defined]
            _DEFAULT.n_non = 0  # type: ignore[attr-defined]
    return _DEFAULT
