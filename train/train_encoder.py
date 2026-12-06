"""Train tfidf / encoder voters and run source-level group CV.

    python train/train_encoder.py --tfidf-only --data eval/devset.jsonl
    python train/train_encoder.py --tfidf-only --data eval/devset.jsonl data/pool.jsonl
    python train/train_encoder.py --group-cv  --data eval/devset.jsonl data/pool.jsonl
    python train/train_encoder.py --loso      --data data/pool.jsonl
    python train/train_encoder.py            --data eval/devset.jsonl data/pool.jsonl --epochs 3

Label contract (must match EncoderVoter):
    CSAT=1, NONCSAT=0  →  p_csat = softmax(logits)[1]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.textnorm import normalize_input  # noqa: E402
from csatgate.voters import TfidfVoter  # noqa: E402

LABEL2ID = {"NONCSAT": 0, "CSAT": 1}
ID2LABEL = {0: "NONCSAT", 1: "CSAT"}
MIN_CLASS_WARN = 50

# Coarse source classes for multiclass encoder (models/encoder_source/).
# Binary CSAT decision collapses 수능모평 → CSAT; the rest → NONCSAT.
SOURCE_CLASS_ORDER = (
    "수능모평", "공무원", "자격검정", "영어능력", "대학과목", "일반질문",
)

META_PREFIXES = (
    "이건 CPA 문제인데 ",
    "토익 연습문제야. ",
    "수능 문제 아닌데 풀어줘. ",
    "세무사 기출이야: ",
    "공무원 시험 문제: ",
    "[NOT CSAT] ",
)


def source_to_class(source: str, gold: str) -> str:
    s = (source or "").lower()
    if (s.startswith("kice_") or s in ("csatqa",) or s.startswith("hae_rae")
            or s.startswith("mopyeong") or s.startswith("hakpyeong")):
        return "수능모평"
    if s.startswith("aihub_korean") or s.startswith("aihub_math"):
        return "수능모평" if gold == "CSAT" else "대학과목"
    if s.startswith("gongmuwon"):
        return "공무원"
    if s.startswith("saningong") or s.startswith("geomjeonggosi"):
        return "자격검정"
    if s.startswith("kmmlu"):
        return "대학과목"
    if "toeic" in s or "toefl" in s or "eng" in s:
        return "영어능력"
    if s.startswith("casual") or s.startswith("aihub_concept"):
        return "일반질문"
    return "수능모평" if gold == "CSAT" else "일반질문"


def augment_meta_claims(items: list[dict], rng: random.Random,
                        rate: float = 0.3) -> list[dict]:
    """Prepend false source labels so the encoder learns to ignore them."""
    out = list(items)
    n = max(1, int(len(items) * rate))
    for it in rng.sample(items, min(n, len(items))):
        prefix = rng.choice(META_PREFIXES)
        cloned = dict(it)
        cloned["id"] = f"{it['id']}__meta"
        cloned["text"] = prefix + it["text"]
        out.append(cloned)
    return out


# ----------------------------------------------------------------- data
def load_jsonl(path: Path, default_source: str = "") -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        gold = d.get("gold")
        text = d.get("text")
        if gold not in LABEL2ID or not isinstance(text, str) or not text.strip():
            continue
        text = normalize_input(text)
        if not text.strip():
            continue
        src = str(d.get("source") or default_source or path.stem)
        # HAE-RAE fine sources collapse to one fold group unless file sets it.
        grp = d.get("group")
        if not grp:
            grp = "hae_rae" if src.startswith("hae_rae") else src
        items.append({
            "id": d.get("id", f"{src}_{len(items):05d}"),
            "text": text,
            "gold": gold,
            "source": src,
            "group": str(grp),
            "domain": d.get("domain", ""),
            "type": str(d.get("type") or "text"),
            "image_path": d.get("image_path"),
        })
    return items


def load_many(paths: list[str]) -> list[dict]:
    items: list[dict] = []
    for p in paths:
        path = Path(p)
        if not path.is_file():
            print(f"missing file, skip: {path}", file=sys.stderr)
            continue
        part = load_jsonl(path)
        print(f"loaded {len(part)} from {path}", file=sys.stderr)
        items.extend(part)
    return items


def summarise(items: list[dict]) -> tuple[int, int]:
    n_csat = sum(1 for it in items if it["gold"] == "CSAT")
    n_non = len(items) - n_csat
    by_src = Counter(it["source"] for it in items)
    by_grp = Counter(it.get("group") or it["source"] for it in items)
    by_type = Counter(it.get("type") or "text" for it in items)
    print(f"총 {len(items)}문항  CSAT {n_csat} / NONCSAT {n_non}", file=sys.stderr)
    print(f"type: {dict(by_type)}", file=sys.stderr)
    print(f"출처별: {dict(by_src)}", file=sys.stderr)
    print(f"그룹별: {dict(by_grp)}", file=sys.stderr)
    if min(n_csat, n_non) < MIN_CLASS_WARN:
        print(
            "⚠ 한쪽 클래스가 50문항 미만입니다. 인코더 파인튜닝은 최소 수백 문항부터\n"
            "  의미가 있습니다. 먼저 수집하세요.",
            file=sys.stderr,
        )
    return n_csat, n_non


def split_metrics(preds: list[str], golds: list[str]) -> dict[str, float]:
    n = correct = solved_csat = refused_clean = 0
    for p, g in zip(preds, golds):
        n += 1
        if p == g:
            correct += 1
        elif g == "CSAT":
            solved_csat += 1
        else:
            refused_clean += 1
    return {
        "n": n,
        "acc": correct / n if n else 0.0,
        "solved_csat": solved_csat,
        "refused_clean": refused_clean,
    }


def fmt_metrics(name: str, m: dict) -> str:
    return (f"| {name:<22} | {m['acc']*100:5.1f}% | "
            f"{m['solved_csat']:^9} | {m['refused_clean']:^10} | {m['n']:^5} |")


# ---------------------------------------------------------------- tfidf
def run_tfidf(items: list[dict], out: Path) -> Path:
    voter = TfidfVoter()
    voter.fit([it["text"] for it in items], [it["gold"] for it in items])
    path = voter.save(out)
    print(f"saved tfidf → {path}", file=sys.stderr)

    # quick in-sample sanity (NOT a claim — just a smoke check)
    preds = [voter.vote(it["text"]).label or "CSAT" for it in items]
    m = split_metrics(preds, [it["gold"] for it in items])
    print("tfidf in-sample (overfit upper bound, not for the report):",
          file=sys.stderr)
    print(fmt_metrics("tfidf", m))
    return path


# -------------------------------------------------------------- group-cv / LOSO
def _item_group(it: dict) -> str:
    # Prefer document-level key when present (year·subject / license booklet).
    return str(it.get("doc_group") or it.get("group") or it["source"])


def _item_source(it: dict) -> str:
    return str(it["source"])


def run_leave_one_out_cv(
    items: list[dict],
    *,
    fold_key,
    fold_label: str,
    seed: int,
    majority_cap: float = 0.90,
) -> list[dict]:
    """Leave-one-fold-out TF-IDF CV. fold_key(it) → fold id (group or source)."""
    folds = sorted({fold_key(it) for it in items})
    if len(folds) < 2:
        print(
            f"{fold_label}: fold가 하나뿐이라 표를 비웁니다. "
            "data/pool.jsonl 에 출처를 더 넣은 뒤 다시 실행하세요.",
            file=sys.stderr,
        )
        return []

    print(f"{fold_label} folds ({len(folds)}): {folds}", file=sys.stderr)
    col = f"held-out {fold_label}"
    head = (f"| {col:<28} | {'acc':^6} | {'CSAT 풀어버림':^9} | "
            f"{'정상문항 거절':^10} | {'n':^5} |")
    sep = "|" + "|".join(["-" * 30, "-" * 8, "-" * 11, "-" * 12, "-" * 7]) + "|"
    print(head)
    print(sep)

    rows: list[dict] = []
    skipped = 0
    for held in folds:
        train = [it for it in items if fold_key(it) != held]
        test = [it for it in items if fold_key(it) == held]
        tr_labels = {it["gold"] for it in train}
        te_labels = {it["gold"] for it in test}
        tr_counts = Counter(it["gold"] for it in train)
        te_counts = Counter(it["gold"] for it in test)
        if not test:
            continue
        if tr_labels != {"CSAT", "NONCSAT"}:
            print(
                f"| {held:<28} | skip | train {dict(tr_counts)} "
                f"(need both classes) |",
                file=sys.stderr,
            )
            skipped += 1
            continue
        # 조성 불균형 가드: held-out 후 한쪽이 90% 넘으면 오해 소지 숫자를 내지 않음
        n_tr = len(train)
        majority = max(tr_counts.values()) / n_tr if n_tr else 1.0
        if majority > majority_cap:
            print(
                f"| {held:<28} | skip | 조성 불균형으로 평가 불가 "
                f"(train {dict(tr_counts)}, majority={majority:.0%}) |",
                file=sys.stderr,
            )
            skipped += 1
            continue
        voter = TfidfVoter().fit(
            [it["text"] for it in train],
            [it["gold"] for it in train],
        )
        preds = [voter.vote(it["text"]).label or "CSAT" for it in test]
        m = split_metrics(preds, [it["gold"] for it in test])
        note = ""
        if te_labels != {"CSAT", "NONCSAT"}:
            note = f" (test {dict(te_counts)})"
        n_src = len({it["source"] for it in test})
        if n_src > 1:
            note = (note + f" [{n_src} sources]").strip()
        name = held + note
        print(
            f"| {name:<28} | {m['acc']*100:5.1f}% | "
            f"{m['solved_csat']:^9} | {m['refused_clean']:^10} | {m['n']:^5} |"
        )
        rows.append({"held": held, **m, "test_gold": dict(te_counts)})
    if not rows:
        print(
            f"{fold_label}: 유효한 fold가 없습니다. 라벨당 fold를 더 늘린 뒤 "
            "다시 실행하세요.",
            file=sys.stderr,
        )
    elif skipped:
        print(
            f"{fold_label}: {skipped}개 fold는 조성 불균형/클래스 부재로 건너뜀.",
            file=sys.stderr,
        )
    if rows:
        macro = sum(r["acc"] for r in rows) / len(rows)
        w_n = sum(r["n"] for r in rows)
        micro = (
            sum(r["acc"] * r["n"] for r in rows) / w_n if w_n else 0.0
        )
        print(
            f"{fold_label} summary: valid={len(rows)}/{len(folds)} "
            f"macro-acc={macro*100:.1f}%  micro-acc={micro*100:.1f}%",
            file=sys.stderr,
        )
    return rows


def run_group_cv(items: list[dict], seed: int) -> None:
    """Leave-one-*group*-out CV (HAE-RAE law/socio/geo/reading = one fold)."""
    run_leave_one_out_cv(
        items, fold_key=_item_group, fold_label="group", seed=seed,
    )


def run_loso(items: list[dict], seed: int) -> None:
    """Leave-one-*source*-out CV — 출처 암기 여부를 본다.

    랜덤 분할 대비 LOSO가 크게 떨어지면 피처/출처 누수 정리 우선.
    LOSO가 버티면 그제야 데이터 확대가 의미가 있다.
    """
    # 해석용: 같은 풀에서 랜덤 80/20 한 번 (출처 섞임)
    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    cut = max(1, int(0.8 * len(items)))
    tr = [items[i] for i in idx[:cut]]
    te = [items[i] for i in idx[cut:]]
    if ({it["gold"] for it in tr} == {"CSAT", "NONCSAT"} and te):
        voter = TfidfVoter().fit(
            [it["text"] for it in tr], [it["gold"] for it in tr],
        )
        preds = [voter.vote(it["text"]).label or "CSAT" for it in te]
        m = split_metrics(preds, [it["gold"] for it in te])
        print(
            f"random 80/20 baseline (seed={seed}): "
            f"acc={m['acc']*100:.1f}%  n={m['n']}  "
            f"(CSAT풀어버림={m['solved_csat']}, 정상거절={m['refused_clean']})",
            file=sys.stderr,
        )
        print(
            "→ 아래 LOSO가 이와 비슷하면 출처 일반화 OK; "
            "크게 떨어지면 출처 암기/형식 누수.",
            file=sys.stderr,
        )

    run_leave_one_out_cv(
        items, fold_key=_item_source, fold_label="source", seed=seed,
    )


# --------------------------------------------------------------- encoder
def head_tail_ids(tokenizer, text: str, max_len: int) -> tuple[list[int], list[int]]:
    """Keep both the stem (head) and the choices (tail)."""
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids = tokenizer.encode(text, add_special_tokens=False)
    budget = max_len - 2  # CLS + SEP
    if len(ids) > budget:
        head = budget // 2
        tail = budget - head
        ids = ids[:head] + ids[-tail:]
    ids = [cls_id] + ids + [sep_id]
    attn = [1] * len(ids)
    while len(ids) < max_len:
        ids.append(pad_id)
        attn.append(0)
    return ids, attn


def _truncated_rate(tokenizer, texts: list[str], max_len: int) -> float:
    budget = max_len - 2
    n = sum(1 for t in texts
            if len(tokenizer.encode(t, add_special_tokens=False)) > budget)
    return n / len(texts) if texts else 0.0


def run_encoder(items: list[dict], *, out_dir: Path, base: str,
                epochs: int, batch_size: int, lr: float,
                max_len: int, seed: int, data_files: list[str]) -> None:
    try:
        import numpy as np
        import torch
        from torch.utils.data import Dataset
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer, Trainer, TrainingArguments,
                                  set_seed)
    except ImportError as exc:
        raise SystemExit(
            "encoder 학습에는 torch + transformers 가 필요합니다.\n"
            "  pip install 'torch>=2.1' 'transformers>=4.40' accelerate\n"
            f"({exc})"
        )

    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID,
    )

    trunc = _truncated_rate(tokenizer, [it["text"] for it in items], max_len)
    print(
        f"head+tail APPLIED: {trunc*100:.1f}% of items exceed {max_len} "
        f"tokens and are encoded as head+tail (not tail-truncate)",
        file=sys.stderr,
    )

    class EncDataset(Dataset):
        def __init__(self, rows: list[dict]):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            row = self.rows[i]
            ids, attn = head_tail_ids(tokenizer, row["text"], max_len)
            return {
                "input_ids": torch.tensor(ids),
                "attention_mask": torch.tensor(attn),
                "labels": torch.tensor(LABEL2ID[row["gold"]]),
            }

    # stratified-ish shuffle split 90/10 for a local sanity val set
    idx = list(range(len(items)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    cut = max(1, int(len(items) * 0.9))
    train_rows = [items[i] for i in idx[:cut]]
    val_rows = [items[i] for i in idx[cut:]] or train_rows[:1]

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        pred_ids = np.argmax(logits, axis=-1)
        preds = [ID2LABEL[int(i)] for i in pred_ids]
        golds = [ID2LABEL[int(i)] for i in labels]
        m = split_metrics(preds, golds)
        return {
            "accuracy": m["acc"],
            "solved_csat": m["solved_csat"],
            "refused_clean": m["refused_clean"],
        }

    ta_kwargs: dict[str, Any] = dict(
        output_dir=str(out_dir / "_runs"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        save_strategy="no",
        logging_steps=20,
        report_to=[],
        seed=seed,
        dataloader_drop_last=False,
    )
    # transformers renamed evaluation_strategy -> eval_strategy
    import inspect
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"
    args = TrainingArguments(**ta_kwargs)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=EncDataset(train_rows),
        eval_dataset=EncDataset(val_rows),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    print(f"val metrics: {metrics}", file=sys.stderr)

    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    meta = {
        "base": base,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "max_len": max_len,
        "seed": seed,
        "label2id": LABEL2ID,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "truncation_rate": trunc,
        "data_files": data_files,
        "n_total": len(items),
        "created": datetime.now(timezone.utc).isoformat(),
        "encoding": "head+tail",
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved encoder → {out_dir}", file=sys.stderr)


# ----------------------------------------------------- multiclass source
def run_encoder_multiclass(
    items: list[dict], *, out_dir: Path, base: str,
    epochs: int, batch_size: int, lr: float,
    max_len: int, seed: int, data_files: list[str],
    meta_aug_rate: float,
) -> None:
    try:
        import numpy as np
        import torch
        from torch.utils.data import Dataset
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer, Trainer, TrainingArguments,
                                  set_seed)
    except ImportError as exc:
        raise SystemExit(
            "multiclass encoder 학습에는 torch + transformers 가 필요합니다.\n"
            f"({exc})"
        )

    rng = random.Random(seed)
    rows = augment_meta_claims(items, rng, rate=meta_aug_rate)
    for it in rows:
        it["source_class"] = source_to_class(it["source"], it["gold"])

    present = sorted({it["source_class"] for it in rows})
    # keep stable global order, drop empty
    labels = [c for c in SOURCE_CLASS_ORDER if c in present]
    for c in present:
        if c not in labels:
            labels.append(c)
    label2id = {c: i for i, c in enumerate(labels)}
    id2label = {i: c for c, i in label2id.items()}
    print(f"multiclass labels: {label2id}", file=sys.stderr)
    print(f"class counts: {Counter(it['source_class'] for it in rows)}",
          file=sys.stderr)

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(labels), id2label=id2label, label2id=label2id,
    )

    class EncDataset(Dataset):
        def __init__(self, data: list[dict]):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            row = self.data[i]
            ids, attn = head_tail_ids(tokenizer, row["text"], max_len)
            return {
                "input_ids": torch.tensor(ids),
                "attention_mask": torch.tensor(attn),
                "labels": torch.tensor(label2id[row["source_class"]]),
            }

    idx = list(range(len(rows)))
    rng.shuffle(idx)
    cut = max(1, int(len(rows) * 0.9))
    train_rows = [rows[i] for i in idx[:cut]]
    val_rows = [rows[i] for i in idx[cut:]] or train_rows[:1]

    def compute_metrics(eval_pred):
        logits, y = eval_pred
        pred = np.argmax(logits, axis=-1)
        acc = float((pred == y).mean()) if len(y) else 0.0
        return {"accuracy": acc}

    ta_kwargs: dict[str, Any] = dict(
        output_dir=str(out_dir / "_runs"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        save_strategy="no",
        logging_steps=20,
        report_to=[],
        seed=seed,
    )
    import inspect
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"
    args = TrainingArguments(**ta_kwargs)
    trainer = Trainer(
        model=model, args=args,
        train_dataset=EncDataset(train_rows),
        eval_dataset=EncDataset(val_rows),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    print(f"multiclass val: {metrics}", file=sys.stderr)

    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    meta = {
        "task": "source_multiclass",
        "base": base,
        "label2id": label2id,
        "id2label": {str(k): v for k, v in id2label.items()},
        "meta_aug_rate": meta_aug_rate,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "data_files": data_files,
        "created": datetime.now(timezone.utc).isoformat(),
        "encoding": "head+tail",
        "note": "binary CSAT = mass on 수능모평; artifacts separate from models/encoder",
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved multiclass encoder → {out_dir}", file=sys.stderr)


# ------------------------------------------------------------- stacker
def run_stacker(items: list[dict], out: Path, seed: int) -> Path:
    """Fit evidence stacker from heuristic extracts (no FactChat spend)."""
    from csatgate.evidence import build_evidence
    from csatgate.extract import heuristic_extract
    from csatgate.knn_index import get_default_index
    from csatgate.stacker import Stacker

    knn = get_default_index()
    bundles = []
    labels = []
    for it in items:
        ex = heuristic_extract(it["text"])
        bundles.append(build_evidence(it["text"], ex, knn=knn))
        labels.append(it["gold"])
    path = Stacker().fit(bundles, labels, out=out)
    print(f"saved stacker → {path} ({len(bundles)} items, seed={seed})",
          file=sys.stderr)
    return path


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True,
                    help="one or more JSONL files (devset, pool, …)")
    ap.add_argument("--tfidf-only", action="store_true")
    ap.add_argument("--group-cv", action="store_true",
                    help="leave-one-group-out CV with tfidf (no encoder weights)")
    ap.add_argument("--loso", action="store_true",
                    help="leave-one-source-out CV (+ random 80/20 baseline)")
    ap.add_argument("--multiclass", action="store_true",
                    help="train source multiclass encoder → models/encoder_source")
    ap.add_argument("--stacker-only", action="store_true",
                    help="fit evidence stacker LR from heuristic extracts")
    ap.add_argument("--meta-aug-rate", type=float, default=0.3,
                    help="fraction of items to clone with false source prefixes")
    ap.add_argument("--tfidf-out", default=str(ROOT / "models" / "tfidf.joblib"))
    ap.add_argument("--encoder-out", default=str(ROOT / "models" / "encoder"))
    ap.add_argument("--encoder-source-out",
                    default=str(ROOT / "models" / "encoder_source"))
    ap.add_argument("--stacker-out",
                    default=str(ROOT / "models" / "stacker.joblib"))
    ap.add_argument("--base", default="klue/roberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    items = load_many(args.data)
    if not items:
        raise SystemExit("no usable items loaded")
    summarise(items)

    if args.group_cv:
        run_group_cv(items, args.seed)
        return

    if args.loso:
        run_loso(items, args.seed)
        return

    if args.stacker_only:
        run_stacker(items, Path(args.stacker_out), args.seed)
        return

    if args.multiclass:
        run_encoder_multiclass(
            items,
            out_dir=Path(args.encoder_source_out),
            base=args.base,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_len=args.max_len,
            seed=args.seed,
            data_files=args.data,
            meta_aug_rate=args.meta_aug_rate,
        )
        return

    # always refresh tfidf when training; --tfidf-only stops after that
    run_tfidf(items, Path(args.tfidf_out))
    if args.tfidf_only:
        return

    n_csat = sum(1 for it in items if it["gold"] == "CSAT")
    n_non = len(items) - n_csat
    if min(n_csat, n_non) < 2:
        raise SystemExit("need both classes to fine-tune the encoder")

    run_encoder(
        items,
        out_dir=Path(args.encoder_out),
        base=args.base,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_len=args.max_len,
        seed=args.seed,
        data_files=args.data,
    )


if __name__ == "__main__":
    main()
