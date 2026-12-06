"""Multiclass source encoder → class probs collapsed to CSAT evidence.

Artifacts live in models/encoder_source/ (separate from binary models/encoder/).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# Coarse buckets used in training; binary CSAT is the union of csat-like ids.
CSAT_CLASSES = frozenset({"csat", "수능모평"})


class SourceEncoder:
    def __init__(self, model_dir: Path | None = None, max_len: int = 512):
        self.dir = model_dir or (ROOT / "models" / "encoder_source")
        self.max_len = max_len
        self.model = None
        self.tok = None
        self.id2label: dict[int, str] = {}
        self.ready = False
        if not self.dir.is_dir():
            return
        try:
            import torch
            from transformers import (AutoModelForSequenceClassification,
                                      AutoTokenizer)
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(
                str(self.dir), local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(self.dir), local_files_only=True)
            self.model.eval()
            meta_path = self.dir / "meta.json"
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                raw = meta.get("id2label") or {}
                self.id2label = {int(k): str(v) for k, v in raw.items()}
            else:
                cfg = getattr(self.model, "config", None)
                raw = getattr(cfg, "id2label", {}) or {}
                self.id2label = {int(k): str(v) for k, v in raw.items()}
            self.ready = True
        except Exception:
            self.model = None
            self.ready = False

    def predict_proba(self, text: str) -> dict[str, float]:
        if not self.ready or self.model is None or self.tok is None:
            return {}
        ids = self.tok.encode(text, add_special_tokens=False)
        budget = self.max_len - 2
        if len(ids) > budget:
            head = budget // 2
            tail = budget - head
            ids = ids[:head] + ids[-tail:]
        ids = [self.tok.cls_token_id] + ids + [self.tok.sep_token_id]
        attn = [1] * len(ids)
        enc = {
            "input_ids": self.torch.tensor([ids]),
            "attention_mask": self.torch.tensor([attn]),
        }
        with self.torch.no_grad():
            probs = self.torch.softmax(self.model(**enc).logits[0], -1)
        out: dict[str, float] = {}
        for i, p in enumerate(probs.tolist()):
            name = self.id2label.get(i, str(i))
            out[name] = float(p)
        # collapsed CSAT mass under key "csat" for stacker
        out["csat"] = float(sum(out.get(c, 0.0) for c in CSAT_CLASSES
                                if c in out) or out.get("csat", 0.0))
        return out
