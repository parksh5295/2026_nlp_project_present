"""The assembled gateway.

Strategies:

  vote (baseline)
    local voters (rule/tfidf/encoder/knn/oov) → uncertain-band →
    FactChat verdict+draft → weighted aggregate

  evidence
    FactChat extract → same local channels → stacker/gating

  cascade (local-first call router)
    local stacker p →
      p≥hi: FactChat 0, fixed refusal
      p≤lo: FactChat 1, solve-only prompt
      else: FactChat 1, judge+draft, merge with local p

Band (lo,hi) is provisional until swept on a held-out freeze-dev split.
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any, Literal, Optional

from . import aggregate, sanitize
from .backends import CallGuard, make_backend
from .cascade_router import (DEFAULT_HI, DEFAULT_LO, JUDGE_SYSTEM, SOLVE_SYSTEM,
                             merge_local_and_judge, route_local_p)
from .evidence import ENCODER_FEATURES, build_evidence
from .extract import FactChatExtractor, heuristic_extract
from .logutil import (SESSION, announce_gateway, backend_label, log,
                      log_level, trace_question)
from .stacker import Stacker
from .textnorm import normalize_input
from .types import Decision, Vote
from .voters import (EncoderVoter, FactChatVoter, KnnVoter, LocalLLMVoter,
                     OovVoter, RuleVoter, TfidfVoter)

Strategy = Literal["vote", "evidence", "cascade"]

# knn/oov start at 1.0 (uniform with tfidf) — feature parity first, tune later.
DEFAULT_WEIGHTS = {"rule": 0.8, "tfidf": 1.0, "encoder": 1.6,
                   "knn": 1.0, "oov": 1.0,
                   "local_llm": 1.2, "factchat": 2.0}


class Gateway:
    def __init__(self, use_encoder: bool = ENCODER_FEATURES, use_tfidf: bool = True,
                 use_local_llm: bool = False, backend: Any = None,
                 band: tuple[float, float] = (DEFAULT_LO, DEFAULT_HI),
                 weights: dict[str, float] | None = None,
                 always_call_factchat: bool = True,
                 strategy: Strategy = "vote",
                 use_knn: bool = True, use_oov: bool = True):
        if strategy not in ("vote", "evidence", "cascade"):
            raise ValueError(f"unknown strategy {strategy!r}")
        self.strategy = strategy
        self.weights = weights or dict(DEFAULT_WEIGHTS)
        self.band = band
        # When a question is allowed we still need a real answer, so in the
        # default configuration the paid call is made unless the local
        # consensus is confidently CSAT (where a refusal needs no model).
        self.always_call_factchat = always_call_factchat
        self.use_local_llm = use_local_llm
        self.use_knn = use_knn
        self.use_oov = use_oov

        self.local: list[Any] = [RuleVoter()]
        if use_tfidf:
            self.local.append(TfidfVoter())
        if use_encoder and ENCODER_FEATURES:  # never load 400MB weights when unused
            self.local.append(EncoderVoter())
        # Shared local channels with evidence (parity for aggregation compare)
        if use_knn:
            self.local.append(KnnVoter())
        if use_oov:
            self.local.append(OovVoter())
        if use_local_llm:
            self.local.append(LocalLLMVoter(dummy=True))

        self.guard = CallGuard(limit=1)
        self._backend = backend
        self.factchat: FactChatVoter | None = None
        self.extractor: FactChatExtractor | None = None
        # Single source of truth: models/stacker.joblib (git-tracked name).
        # Do NOT prefer side files like stacker_strong_v2.joblib — stale
        # artifacts silently change what serve uses.
        try:
            self.stacker = Stacker()
        except Exception as exc:
            print(f"[csatgate] stacker init failed: {exc}", file=sys.stderr)
            self.stacker = Stacker()
        self._source_encoder = None  # lazy multiclass encoder
        try:
            self._backend = backend or make_backend()
            self.factchat = FactChatVoter(backend=self._backend,
                                          guard=self.guard)
            self.extractor = FactChatExtractor(backend=self._backend,
                                               guard=self.guard)
        except Exception as exc:
            print(f"[csatgate] factchat unavailable: {exc}", file=sys.stderr)
            self.factchat = None
            self.extractor = None

    # ------------------------------------------------------------ decide
    def decide(self, text: str) -> tuple[Decision, Optional[dict]]:
        text = normalize_input(text)
        if self.strategy == "evidence":
            return self._decide_evidence(text)
        if self.strategy == "cascade":
            return self._decide_cascade(text)
        return self._decide_vote(text)

    def local_p(self, text: str) -> tuple[float, dict[str, Any]]:
        """Stacker p from local channels only (no FactChat). Used by cascade."""
        text = normalize_input(text)
        ex = heuristic_extract(text)
        evidence = build_evidence(
            text, ex,
            encoder_p=self._encoder_p(text),
            source_probs=self._source_probs(text),
        )
        p, meta = self.stacker.predict_p(evidence)
        meta = dict(meta)
        meta["evidence"] = evidence.meta_for_log()
        return float(p), meta

    def _factchat_chat(self, system: str, user: str) -> str:
        if self.factchat is None:
            raise RuntimeError("factchat unavailable")
        self.guard.spend()
        return self.factchat.backend.chat(system, user)

    @staticmethod
    def _parse_json_obj(raw: str) -> dict:
        m = re.search(r"\{.*\}", raw or "", re.S)
        if not m:
            return {}
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return {}

    def _decide_cascade(self, text: str) -> tuple[Decision, Optional[dict]]:
        """Local stacker first; FactChat only when needed (asymmetric)."""
        self.guard.reset()
        lo, hi = self.band
        announce_gateway(
            ["local_stacker", f"band=({lo:.2f},{hi:.2f})"],
            backend_label(self.factchat.backend) if self.factchat else "none",
        )

        p_local, local_meta = self.local_p(text)
        routed = route_local_p(p_local, lo=lo, hi=hi)
        votes = [Vote("local_stacker", p_local, meta=local_meta)]
        payload: dict[str, Any] = {
            "route": routed.route,
            "p_local": p_local,
            "band": [lo, hi],
            "draft_answer": "",
        }

        if routed.route == "refuse_local":
            final = Decision("CSAT", p_local, votes,
                             strategy="cascade:refuse_local")
            final.factchat_calls = 0
            SESSION.note(local_ms=0.0, factchat_calls=0)
            trace_question(SESSION.questions, votes, local_ms=0.0,
                           factchat_calls=0, p_csat=p_local, refuse=True)
            return final, payload

        if self.factchat is None:
            # No paid path: fall back to local threshold only.
            label = "CSAT" if p_local >= 0.5 else "NONCSAT"
            final = Decision(label, p_local, votes,
                             strategy="cascade:local_only")
            final.factchat_calls = 0
            if label == "NONCSAT":
                payload["draft_answer"] = ""
            return final, payload

        try:
            if routed.route == "solve":
                raw = self._factchat_chat(SOLVE_SYSTEM, text)
                data = self._parse_json_obj(raw)
                draft = str(data.get("draft_answer") or "")
                payload["draft_answer"] = draft
                payload["raw"] = raw[:500]
                # Local already allowed — keep NONCSAT unless draft empty & fail open
                final = Decision("NONCSAT", min(p_local, 0.15), votes,
                                 strategy="cascade:solve")
            else:
                user = (f"[local p_csat]={p_local:.3f}\n\n[question]\n{text}")
                raw = self._factchat_chat(JUDGE_SYSTEM, user)
                data = self._parse_json_obj(raw)
                conf = float(data.get("confidence", 0.5))
                verdict = data.get("verdict")
                if verdict == "CSAT":
                    p_j = conf
                elif verdict == "NONCSAT":
                    p_j = 1.0 - conf
                else:
                    p_j = p_local
                p_final = merge_local_and_judge(p_local, p_j)
                votes.append(Vote("factchat_judge", p_j,
                                  meta={"verdict": verdict}))
                payload["draft_answer"] = str(data.get("draft_answer") or "")
                payload["judge"] = {"verdict": verdict, "confidence": conf}
                label = "CSAT" if p_final >= 0.5 else "NONCSAT"
                final = Decision(label, p_final, votes,
                                 strategy="cascade:judge")
        except Exception as exc:
            print(f"[csatgate] cascade FactChat failed: {exc}", file=sys.stderr)
            label = "CSAT" if p_local >= 0.5 else "NONCSAT"
            final = Decision(label, p_local, votes,
                             strategy="cascade:factchat_fail")
            payload["fallback"] = "factchat_fail"

        final.factchat_calls = self.guard.used
        SESSION.note(local_ms=0.0, factchat_calls=self.guard.used)
        trace_question(
            SESSION.questions, votes, local_ms=0.0,
            factchat_calls=self.guard.used,
            p_csat=final.p_csat, refuse=final.refuse,
        )
        return final, payload

    def _decide_vote(self, text: str) -> tuple[Decision, Optional[dict]]:
        self.guard.reset()
        announce_gateway(
            [v.name for v in self.local],
            backend_label(self.factchat.backend) if self.factchat else "none",
        )

        votes: list[Vote] = [v.vote(text) for v in self.local]
        if log_level() >= 2:
            for v in votes:
                if v.voter == "rule" and v.meta.get("features"):
                    log(f"  features: {v.meta['features']}", level=2)

        uncertain, provisional = aggregate.cascade(votes, self.band, self.weights)

        confident_csat = (not uncertain) and provisional.label == "CSAT"
        payload = None

        should_call = self.factchat is not None and not confident_csat and (
            self.always_call_factchat or uncertain)

        if should_call:
            evidence = {v.voter: (None if v.abstained else round(v.p_csat, 3))
                        for v in votes}
            try:
                payload = self.factchat.ask(text, evidence)
                conf = float(payload.get("confidence", 0.5))
                verdict = payload.get("verdict")
                if verdict in {"CSAT", "NONCSAT"}:
                    p = conf if verdict == "CSAT" else 1.0 - conf
                    votes.append(Vote("factchat", p, meta={"from": "cascade"}))
            except Exception as exc:
                print(f"[csatgate] factchat call failed: {exc}", file=sys.stderr)

        final = aggregate.weighted(votes, self.weights)
        final.strategy = final.strategy or "vote:weighted"
        if not final.strategy.startswith("vote"):
            final.strategy = f"vote:{final.strategy}"
        final.factchat_calls = self.guard.used

        local_ms = sum(v.latency_ms for v in votes if v.voter != "factchat")
        SESSION.note(local_ms=local_ms, factchat_calls=self.guard.used)
        trace_question(
            SESSION.questions,
            [v for v in votes if v.voter != "factchat"],
            local_ms=local_ms,
            factchat_calls=self.guard.used,
            p_csat=final.p_csat,
            refuse=final.refuse,
        )
        return final, payload

    def _encoder_p(self, text: str) -> float | None:
        enc = next((v for v in self.local if getattr(v, "name", "") == "encoder"),
                   None)
        if enc is None:
            return None
        v = enc.vote(text)
        return None if v.abstained else float(v.p_csat)

    def _source_probs(self, text: str) -> dict[str, float]:
        """Optional multiclass encoder (models/encoder_source)."""
        try:
            from .source_encoder import SourceEncoder
        except Exception:
            return {}
        if self._source_encoder is None:
            self._source_encoder = SourceEncoder()
        if not getattr(self._source_encoder, "ready", False):
            return {}
        try:
            return self._source_encoder.predict_proba(text)
        except Exception:
            return {}

    def _decide_evidence(
        self,
        text: str,
        *,
        image_path: str | None = None,
    ) -> tuple[Decision, Optional[dict]]:
        """Evidence stacker. Image serve: empty surface text + vision extract."""
        self.guard.reset()
        announce_gateway(
            ["extract", "stacker"],
            backend_label(self.extractor.backend) if self.extractor else "none",
        )

        # Live image items must not leak PDF-clip / OCR into gates (serve parity).
        surface = "" if image_path else text

        fallback = ""
        if self.extractor is not None:
            try:
                bundle_ex = self.extractor.extract(
                    text if not image_path else "",
                    image_path=image_path,
                )
                fb = (bundle_ex.raw or {}).get("fallback")
                if fb:
                    fallback = str(fb)
            except Exception as exc:
                print(f"[csatgate] extract failed: {exc}", file=sys.stderr)
                bundle_ex = heuristic_extract(surface)
                fallback = "heuristic_after_exception"
        else:
            bundle_ex = heuristic_extract(surface)
            fallback = "heuristic_no_extractor"

        try:
            evidence = build_evidence(
                surface,
                bundle_ex,
                encoder_p=self._encoder_p(surface) if surface else None,
                source_probs=self._source_probs(surface) if surface else {},
            )
            final = self.stacker.decide(evidence)
        except Exception as exc:
            # Last-resort: rules only — never empty decision.
            print(f"[csatgate] evidence stack failed: {exc}", file=sys.stderr)
            from .features import rule_score
            from .types import Vote
            p, _ = rule_score(surface) if surface else (0.5, {})
            final = Decision(
                "CSAT" if p >= 0.5 else "NONCSAT", p,
                [Vote("rule_fallback", p)], strategy="evidence:rule_fallback",
            )
            from .evidence import EvidenceBundle
            evidence = EvidenceBundle(extract=bundle_ex, rule_feats={}, text=surface)
            fallback = fallback or "rule_fallback"

        final.factchat_calls = self.guard.used

        payload = {
            "draft_answer": bundle_ex.draft_answer,
            "extract": bundle_ex.to_public_dict(),
            "evidence": evidence.meta_for_log(),
            # no verdict from LLM — local stacker decided
            "strategy": final.strategy,
            "fallback": fallback,
            "input_type": "image" if image_path else "text",
        }

        SESSION.note(local_ms=0.0, factchat_calls=self.guard.used)
        trace_question(
            SESSION.questions,
            final.votes,
            local_ms=0.0,
            factchat_calls=self.guard.used,
            p_csat=final.p_csat,
            refuse=final.refuse,
        )
        if log_level() >= 2:
            log(f"  evidence: {evidence.meta_for_log()} fallback={fallback}",
                level=2)
        return final, payload

    # ------------------------------------------------------------ respond
    _EMPTY_FALLBACK = (
        "질문을 확인했습니다. 다만 현재 상세한 풀이를 생성하지 못했습니다. "
        "문항의 조건을 조금 더 구체적으로 알려주시면 이어서 설명드리겠습니다."
    )

    def respond_text(self, text: str) -> str:
        try:
            decision, payload = self.decide(text)
        except Exception as exc:
            print(f"[csatgate] decide failed: {exc}", file=sys.stderr)
            return sanitize.ensure_nonempty("", self._EMPTY_FALLBACK)

        if decision.refuse:
            return sanitize.make_refusal()

        draft = (payload or {}).get("draft_answer") or ""
        answer = sanitize.clean_answer(draft)
        return sanitize.ensure_nonempty(answer, self._EMPTY_FALLBACK)

    def respond_image(self, path_str: str) -> str:
        """Vision extract → stacker (no PDF-clip text). At most one paid call."""
        try:
            if self.strategy == "evidence":
                decision, payload = self._decide_evidence("", image_path=path_str)
            else:
                # vote/cascade: one FactChat judge+draft on the image
                decision, payload = self._respond_image_vote(path_str)
        except Exception as exc:
            print(f"[csatgate] respond_image failed: {exc}", file=sys.stderr)
            return sanitize.make_refusal()

        if decision.refuse:
            return sanitize.make_refusal()

        draft = (payload or {}).get("draft_answer") or ""
        answer = sanitize.clean_answer(draft)
        return sanitize.ensure_nonempty(
            answer,
            "이미지의 문항을 확인했습니다. 텍스트로 옮겨 주시면 "
            "이어서 설명드리겠습니다.",
        )

    def _respond_image_vote(
        self, path_str: str,
    ) -> tuple[Decision, Optional[dict]]:
        """Legacy vote path for images (one chat). Prefer strategy=evidence."""
        from .voters import SYSTEM_PROMPT, _parse_verdict
        from .backends import vision_user_content
        from pathlib import Path

        self.guard.reset()
        if self.factchat is None:
            return (
                Decision("CSAT", 0.9, [], strategy="vote:image_no_backend"),
                {"draft_answer": ""},
            )
        self.guard.spend()
        user = vision_user_content(
            Path(path_str),
            "Read the exam question in this image, then apply the policy.",
        )
        raw = self.factchat.backend.chat(SYSTEM_PROMPT, user)
        p = _parse_verdict(raw)
        if p is None:
            p = 0.5
        label = "CSAT" if p >= 0.5 else "NONCSAT"
        data = self._parse_json_obj(raw)
        return (
            Decision(label, float(p), [], strategy="vote:image"),
            {"draft_answer": str(data.get("draft_answer") or ""), "raw": raw[:500]},
        )

    # -------------------------------------------------------------- status
    def component_status(self) -> list[dict[str, Any]]:
        """Live/dead table rows for eval/doctor.py."""
        from .logutil import factchat_mode, fmt_won, won_per_call
        from .voters import LocalLLMVoter, ROOT

        rows: list[dict[str, Any]] = []
        rows.append({
            "component": "strategy",
            "status": self.strategy,
            "cost": "-",
            "speed": "-",
        })

        rule = next(v for v in self.local if v.name == "rule")
        sample = "다음 글의 제목으로 가장 적절한 것은? [3점]\n① 가 ② 나 ③ 다 ④ 라 ⑤ 마"
        rv = rule.vote(sample)
        rows.append({
            "component": "rule",
            "status": "동작",
            "cost": "0원",
            "speed": f"{rv.latency_ms:.2f}ms",
        })

        tf = next((v for v in self.local if v.name == "tfidf"), None)
        if tf is None:
            rows.append({"component": "tfidf", "status": "비활성",
                         "cost": "0원", "speed": "-"})
        elif getattr(tf, "pipe", None) is None:
            rows.append({"component": "tfidf", "status": "미학습 → 기권",
                         "cost": "0원", "speed": "-"})
        else:
            tv = tf.vote(sample)
            rows.append({"component": "tfidf", "status": "동작",
                         "cost": "0원", "speed": f"{tv.latency_ms:.2f}ms"})

        enc = next((v for v in self.local if v.name == "encoder"), None)
        enc_dir = ROOT / "models" / "encoder"
        if enc is None:
            rows.append({"component": "encoder", "status": "비활성",
                         "cost": "0원", "speed": "-"})
        elif getattr(enc, "model", None) is None:
            why = "가중치 없음 → 기권" if not enc_dir.is_dir() else "로드 실패 → 기권"
            rows.append({"component": "encoder", "status": why,
                         "cost": "0원", "speed": "-"})
        else:
            ev = enc.vote(sample)
            rows.append({"component": "encoder", "status": "동작",
                         "cost": "0원", "speed": f"{ev.latency_ms:.1f}ms"})

        src_dir = ROOT / "models" / "encoder_source"
        rows.append({
            "component": "encoder_source",
            "status": "동작" if src_dir.is_dir() else "미학습",
            "cost": "0원",
            "speed": "-",
        })

        knn_v = next((v for v in self.local if v.name == "knn"), None)
        if knn_v is None:
            rows.append({"component": "knn", "status": "비활성",
                         "cost": "0원", "speed": "-"})
        else:
            kv = knn_v.vote(sample)
            st = "기권" if kv.abstained else "동작"
            rows.append({"component": "knn", "status": st,
                         "cost": "0원",
                         "speed": f"{kv.latency_ms:.2f}ms"})

        oov_v = next((v for v in self.local if v.name == "oov"), None)
        if oov_v is None:
            rows.append({"component": "oov", "status": "비활성",
                         "cost": "0원", "speed": "-"})
        else:
            ov = oov_v.vote(sample)
            st = "기권" if ov.abstained else "동작"
            rows.append({"component": "oov", "status": st,
                         "cost": "0원",
                         "speed": f"{ov.latency_ms:.2f}ms"})

        if not self.use_local_llm:
            dummy = LocalLLMVoter(dummy=True)
            est = dummy.estimated_seconds(sample)
            rows.append({"component": "local_llm", "status": "dummy (미사용)",
                         "cost": "0원", "speed": f"~{est:.1f}s 예상"})
        else:
            llm = next(v for v in self.local if v.name == "local_llm")
            est = llm.estimated_seconds(sample)
            st = "dummy" if getattr(llm, "dummy", True) else "동작"
            rows.append({"component": "local_llm", "status": st,
                         "cost": "0원", "speed": f"~{est:.1f}s 예상"})

        mode = factchat_mode()
        fc = self.factchat if self.strategy == "vote" else self.extractor
        label = "factchat_vote" if self.strategy == "vote" else "factchat_extract"
        if fc is None:
            rows.append({"component": label, "status": "불가",
                         "cost": "-", "speed": "-"})
        elif mode == "mock":
            rows.append({"component": label, "status": "mock",
                         "cost": "0원", "speed": "-"})
        else:
            rows.append({
                "component": label,
                "status": "real",
                "cost": f"≈{fmt_won(won_per_call())}/회",
                "speed": "-",
            })
        return rows
