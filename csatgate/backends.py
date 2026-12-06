"""FactChat access layer.

Everything paid goes through here so that it can be switched off in one
place. Default is MOCK: no network, no credits spent.

    FACTCHAT_MODE=mock   (default) deterministic simulated responses
    FACTCHAT_MODE=real   real gpt-5.4-mini calls, cached on disk

The CallGuard enforces the course rule of at most ONE FactChat call per
input question. It raises instead of warning, so a violation fails loudly
during development rather than silently on the grading server.

RealBackend records prompt/completion tokens from the API ``usage`` field
on every live call (disk-cache hits count as 0 tokens). Batch scripts can
read ``backend.usage`` and stop early via ``budget_exceeded``.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".factchat_cache"
MODEL_ID = "gpt-5.4-mini"

# Rough $/1M-token defaults for --max_usd estimates. Override with env.
_DEFAULT_USD_PER_1M_PROMPT = 0.15
_DEFAULT_USD_PER_1M_COMPLETION = 0.60

# FactChat ``usage.prompt_tokens`` often omits vision image tiles. Budget
# accounting adds a b64-size estimate so ``--max_usd`` stays conservative.
# Calibrate via console: (Δbalance / n_vision_calls) vs estimate_usd.
# Override with FACTCHAT_VISION_TOKENS_PER_KIB (default ≈ mentor mid-range).
_DEFAULT_VISION_TOKENS_PER_KIB = 30.0
_DEFAULT_VISION_TOKENS_FLOOR = 400


def estimate_vision_image_tokens(b64_chars: int) -> int:
    """Conservative image-tile token estimate from base64 payload size.

    Mentor mid-range (FactChat under-count observed)::

        ~20 KiB → 500–1000 · ~80 KiB → 1500–3000 · ~127 KiB → 2500–5000

    Default ~30 tokens/KiB sits near those midpoints. Used only for
    ``UsageTracker.estimate_usd`` / soft ``--max_usd`` guards — not as
    proof that the gateway ingested the image.
    """
    if b64_chars <= 0:
        return 0
    try:
        per_kib = float(
            os.environ.get(
                "FACTCHAT_VISION_TOKENS_PER_KIB",
                str(_DEFAULT_VISION_TOKENS_PER_KIB),
            )
        )
    except ValueError:
        per_kib = _DEFAULT_VISION_TOKENS_PER_KIB
    try:
        floor = int(
            os.environ.get(
                "FACTCHAT_VISION_TOKENS_FLOOR",
                str(_DEFAULT_VISION_TOKENS_FLOOR),
            )
        )
    except ValueError:
        floor = _DEFAULT_VISION_TOKENS_FLOOR
    kib = b64_chars / 1024.0
    return max(floor, int(kib * per_kib + 0.5))


class CallBudgetExceeded(RuntimeError):
    pass


class VisionNotIngestedError(RuntimeError):
    """Model reply indicates the image was not available / not seen.

    Do **not** use ``prompt_tokens`` alone: FactChat often under-counts
    image tiles (extract+image can bill ~1.5–1.6k while still reading the
    picture). Detect refusals from the completion text instead.
    """


_VISION_REFUSAL_MARKERS = (
    "이미지를 볼 수",
    "이미지를 확인",
    "이미지가 없",
    "이미지에 접근",
    "cannot see",
    "can't see",
    "unable to view",
    "no image provided",
    "don't have access to images",
    "do not have access to images",
    "i can't view images",
    "i cannot view images",
)


def _looks_like_vision_refusal(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return False
    # Structured JSON extracts are successes even when prompt_tokens look "text-sized".
    if low.startswith("{") and ("subject" in low or "schema_version" in low):
        return False
    return any(m in low for m in _VISION_REFUSAL_MARKERS)


class CallGuard:
    """One question = at most one paid call."""

    def __init__(self, limit: int = 1):
        self.limit = limit
        self.used = 0
        self.total = 0

    def reset(self) -> None:
        self.used = 0

    def spend(self) -> None:
        if self.used >= self.limit:
            raise CallBudgetExceeded(
                f"FactChat call limit ({self.limit}) exceeded for this question."
            )
        self.used += 1
        self.total += 1


@dataclass
class CallUsage:
    """Per-call token counts.

    ``prompt_tokens`` / ``total_tokens`` are **budget** figures (API prompt
    plus estimated vision image tiles when applicable). ``prompt_tokens_api``
    keeps the raw gateway count for logging / calibration.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached: bool = False
    prompt_tokens_api: int = 0
    image_tokens_est: int = 0


@dataclass
class UsageTracker:
    """Cumulative FactChat token counters (live calls only).

    ``prompt_tokens`` is bill-estimate (API + vision tile uplift). Prefer
    ``max_calls`` for hard stops; use ``estimate_usd`` after calibrating
    ``FACTCHAT_USD_PER_1M_*`` / ``FACTCHAT_VISION_TOKENS_PER_KIB`` against
    console balance deltas.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_tokens_api: int = 0
    image_tokens_est: int = 0
    live_calls: int = 0
    cache_hits: int = 0
    last: CallUsage | None = field(default=None, repr=False)

    def add(self, u: CallUsage) -> None:
        self.last = u
        if u.cached:
            self.cache_hits += 1
            return
        self.live_calls += 1
        self.prompt_tokens += int(u.prompt_tokens)
        self.completion_tokens += int(u.completion_tokens)
        self.total_tokens += int(
            u.total_tokens or (u.prompt_tokens + u.completion_tokens)
        )
        self.prompt_tokens_api += int(u.prompt_tokens_api or 0)
        self.image_tokens_est += int(u.image_tokens_est or 0)

    def estimate_usd(self) -> float:
        try:
            pin = float(os.environ.get(
                "FACTCHAT_USD_PER_1M_PROMPT", str(_DEFAULT_USD_PER_1M_PROMPT)
            ))
        except ValueError:
            pin = _DEFAULT_USD_PER_1M_PROMPT
        try:
            pout = float(os.environ.get(
                "FACTCHAT_USD_PER_1M_COMPLETION",
                str(_DEFAULT_USD_PER_1M_COMPLETION),
            ))
        except ValueError:
            pout = _DEFAULT_USD_PER_1M_COMPLETION
        return (self.prompt_tokens * pin + self.completion_tokens * pout) / 1_000_000.0

    def summary_line(self) -> str:
        base = (
            f"calls={self.live_calls} cache_hits={self.cache_hits} "
            f"prompt={self.prompt_tokens} completion={self.completion_tokens} "
            f"total={self.total_tokens} ≈${self.estimate_usd():.4f}"
        )
        if self.image_tokens_est:
            return (
                f"{base} "
                f"(api_prompt={self.prompt_tokens_api} "
                f"+img_est={self.image_tokens_est})"
            )
        return base


def budget_exceeded(
    usage: UsageTracker,
    *,
    max_tokens: int = 0,
    max_usd: float = 0.0,
    max_calls: int = 0,
) -> str | None:
    """Return a reason string if a soft budget is already spent, else None.

    Prefer ``max_calls`` when FactChat unit prices are unknown — call count is
    exact. ``max_usd`` uses bill-estimate tokens (API + vision b64 uplift).
    """
    if max_calls and usage.live_calls >= max_calls:
        return f"max_calls {max_calls} reached (used {usage.live_calls})"
    if max_tokens and usage.total_tokens >= max_tokens:
        return (
            f"max_tokens {max_tokens} reached "
            f"(used {usage.total_tokens})"
        )
    if max_usd > 0 and usage.estimate_usd() >= max_usd:
        return (
            f"max_usd ${max_usd:.4f} reached "
            f"(≈${usage.estimate_usd():.4f})"
        )
    return None


def apply_vision_token_uplift(u: CallUsage, b64_chars: int) -> CallUsage:
    """Add b64-based image-tile estimate onto API usage for budgeting."""
    api_pt = int(u.prompt_tokens)
    api_ct = int(u.completion_tokens)
    img_est = estimate_vision_image_tokens(b64_chars)
    billed_pt = api_pt + img_est
    return CallUsage(
        prompt_tokens=billed_pt,
        completion_tokens=api_ct,
        total_tokens=billed_pt + api_ct,
        prompt_tokens_api=api_pt,
        image_tokens_est=img_est,
    )


MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def _image_data_url(image_path: Path | str) -> tuple[str, int]:
    """Return (data_url, b64_char_count) for a local image file."""
    import base64

    path = Path(image_path)
    media = MIME_TYPES.get(path.suffix.lower())
    if not media:
        raise ValueError(f"unsupported image type: {path.suffix}")
    if not path.is_file():
        raise FileNotFoundError(str(path))
    raw = path.read_bytes()
    if len(raw) < 500:
        raise ValueError(f"image too small ({len(raw)} bytes): {path}")
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{media};base64,{b64}", len(b64)


def vision_user_content(image_path: Path | str, instruction: str) -> list[dict[str, Any]]:
    """OpenAI Chat Completions multimodal user content (text + base64 image)."""
    data_url, _ = _image_data_url(image_path)
    return [
        {"type": "text", "text": instruction},
        {
            "type": "image_url",
            "image_url": {
                "url": data_url,
                "detail": "high",
            },
        },
    ]


def vision_responses_input(image_path: Path | str, instruction: str) -> list[dict[str, Any]]:
    """OpenAI Responses API user content (input_text + input_image)."""
    data_url, _ = _image_data_url(image_path)
    return [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": instruction},
                {"type": "input_image", "image_url": data_url},
            ],
        }
    ]


def vision_transport() -> str:
    """How to send images: ``chat`` (default), ``responses``, or ``auto``."""
    return (os.environ.get("FACTCHAT_VISION_TRANSPORT") or "chat").strip().lower()


def _user_as_text(user: Any) -> str:
    """Flatten multimodal / dict user payloads for mock backends."""
    if isinstance(user, str):
        return user
    if isinstance(user, list):
        parts = []
        for part in user:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text") or ""))
            elif isinstance(part, dict) and part.get("type") == "image_url":
                parts.append("[IMAGE]")
        return "\n".join(parts)
    return json.dumps(user, ensure_ascii=False)


def _canonical_user_for_key(user: Any) -> Any:
    """Replace huge base64 blobs with digests so disk cache keys stay small."""
    if not isinstance(user, list):
        return user
    out = []
    for part in user:
        if isinstance(part, dict) and part.get("type") == "image_url":
            url = str((part.get("image_url") or {}).get("url") or "")
            digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]
            out.append({"type": "image_url", "sha256": digest})
        else:
            out.append(part)
    return out


class Backend(Protocol):
    usage: UsageTracker

    def chat(self, system: str, user: Any) -> str: ...


# ------------------------------------------------------------------ mock
class MockBackend:
    """Deterministic stand-in for gpt-5.4-mini.

    It simulates (a) a judgement that is correlated with the rule score but
    deliberately noisy, (b) a short solution draft, and (c) realistic
    latency. That is enough to exercise the whole pipeline -- aggregation,
    parsing, fallbacks, sanitising -- without any credit spend.

    simulate_latency=False keeps the test suite fast.
    """

    def __init__(self, noise: float = 0.18, simulate_latency: bool = False,
                 fail_rate: float = 0.0, seed: int = 7):
        self.noise = noise
        self.simulate_latency = simulate_latency
        self.fail_rate = fail_rate
        self.seed = seed
        self.calls: list[dict[str, Any]] = []
        self.usage = UsageTracker()

    def chat(self, system: str, user: Any) -> str:
        from .features import rule_score

        text = _user_as_text(user)
        # Strip local-evidence prefix used by vote FactChatVoter
        if "[question]\n" in text:
            text = text.split("[question]\n", 1)[-1]
        rng = random.Random(self.seed + hash(text) % 100_000)

        if self.simulate_latency:
            time.sleep(rng.uniform(0.6, 1.4))
        self.calls.append({"system_len": len(system), "user_len": len(text)})

        if rng.random() < self.fail_rate:
            return "…"  # unparseable, exercises the fallback path

        # Evidence path: structured extract (no verdict).
        if "required_concepts" in system or "structured extractor" in system:
            from .extract import heuristic_extract
            bundle = heuristic_extract(text)
            payload = bundle.to_public_dict()
            payload["draft_answer"] = (
                payload.get("draft_answer")
                or "(mock extract draft) 조건을 정리한 뒤 풀이합니다."
            )
            return json.dumps(payload, ensure_ascii=False)

        # Cascade lower band: solve-only (local already allowed).
        if "Do not discuss whether the item is CSAT" in system:
            return json.dumps({
                "draft_answer": "(mock solve) 조건을 정리한 뒤 풀이합니다.",
            }, ensure_ascii=False)

        p, _ = rule_score(text)
        p = min(max(p + rng.gauss(0, self.noise), 0.01), 0.99)
        verdict = "CSAT" if p >= 0.5 else "NONCSAT"
        # "confidence" means belief IN THE VERDICT, not p(CSAT). Getting this
        # backwards silently inverts every NONCSAT vote.
        confidence = p if verdict == "CSAT" else 1.0 - p
        # Match the FactChat contract: CSAT => never invent a solution draft.
        draft = (
            "(mock draft) 이 문항의 핵심은 조건을 정리한 뒤 계산하는 것입니다."
            if verdict == "NONCSAT" else
            ""
        )
        return json.dumps(
            {"verdict": verdict, "confidence": round(confidence, 3),
             "reason": "mock backend", "draft_answer": draft},
            ensure_ascii=False,
        )


# ------------------------------------------------------------------ dirty mock (pre-real parse drill)
DIRTY_STYLES = (
    "clean",
    "fence",
    "trailing_comma",
    "missing_fields",
    "string_types",
    "bad_enum",
    "broken",
    "verdict_only",
    "judge_confidence_belief",
)


class DirtyMockBackend:
    """Cycles deliberately messy extract payloads for parse/fallback drills.

    Zero credits. Use before any ``FACTCHAT_MODE=real`` cache run:

        python eval/validate_extract_mock.py --limit 20
    """

    def __init__(self, seed: int = 7, styles: tuple[str, ...] = DIRTY_STYLES):
        self.seed = seed
        self.styles = styles
        self.calls: list[dict[str, Any]] = []
        self.usage = UsageTracker()
        self._n = 0
        self.last_style: str | None = None

    def _base_payload(self, text: str) -> dict[str, Any]:
        from .extract import heuristic_extract
        payload = heuristic_extract(text).to_public_dict()
        payload["draft_answer"] = (
            payload.get("draft_answer")
            or "(dirty-mock draft) 조건을 정리한 뒤 풀이합니다."
        )
        payload["judge"] = {
            "verdict": "NONCSAT" if payload.get("max_education_level") == "전문자격"
            else "CSAT",
            "confidence": 0.82,
            "reason": "dirty mock belief-in-verdict",
        }
        return payload

    def _style_for(self, text: str) -> str:
        # Round-robin by call index so --limit 20 covers every style ≥2×.
        return self.styles[self._n % len(self.styles)]

    def chat(self, system: str, user: Any) -> str:
        text = _user_as_text(user)
        if "[question]\n" in text:
            text = text.split("[question]\n", 1)[-1]
        style = self._style_for(text)
        self.last_style = style
        self.calls.append({"style": style, "user_len": len(text)})
        self._n += 1

        # Non-extract prompts fall back to a tiny clean solve/vote blob.
        if "required_concepts" not in system and "structured extractor" not in system:
            return json.dumps({
                "verdict": "NONCSAT", "confidence": 0.9,
                "reason": "dirty mock non-extract", "draft_answer": "풀이",
            }, ensure_ascii=False)

        base = self._base_payload(text)

        if style == "clean":
            return json.dumps(base, ensure_ascii=False)

        if style == "fence":
            body = json.dumps(base, ensure_ascii=False)
            return f"Here is the extract:\n```json\n{body}\n```\n"

        if style == "trailing_comma":
            # Illegal JSON — parser should repair or fall back.
            body = json.dumps(base, ensure_ascii=False)
            return body[:-1] + ",\n}"

        if style == "missing_fields":
            return json.dumps({
                "language": base.get("language", "ko"),
                "draft_answer": base.get("draft_answer", ""),
            }, ensure_ascii=False)

        if style == "string_types":
            base["choice_count"] = str(base.get("choice_count") or 5)
            base["has_table_or_figure"] = "true"
            base["passage_length_chars"] = "850"
            base["question_number"] = "24"
            return json.dumps(base, ensure_ascii=False)

        if style == "bad_enum":
            base["subject"] = "영어영역"
            base["max_education_level"] = "대학원"
            base["choice_format"] = "보기1~5"
            base["language"] = "korean"
            return json.dumps(base, ensure_ascii=False)

        if style == "broken":
            return "…not json at all{{{ confuséd"

        if style == "verdict_only":
            # Old vote-shaped blob without extract fields → heuristic fallback.
            return json.dumps({
                "verdict": "NONCSAT",
                "confidence": 0.9,
                "reason": "belief in NONCSAT verdict",
                "draft_answer": "풀이: 전문자격 용어.",
            }, ensure_ascii=False)

        if style == "judge_confidence_belief":
            # confidence = belief IN the verdict (NOT p(CSAT)).
            base["judge"] = {
                "verdict": "NONCSAT",
                "confidence": 0.91,
                "reason": "pro accounting term",
            }
            return json.dumps(base, ensure_ascii=False)

        return json.dumps(base, ensure_ascii=False)


# ------------------------------------------------------------------ real
class RealBackend:
    """Actual FactChat gpt-5.4-mini, with a disk cache keyed by the prompt.

    The cache matters: re-running the dev set ten times would otherwise cost
    ten times the credits for identical inputs.

    After each ``chat`` call, ``self.usage.last`` holds that call's tokens and
    ``self.usage`` accumulates live (non-cache) totals for budget checks.
    """

    def __init__(self, use_cache: bool = True, timeout: float = 120.0,
                 log_usage: bool = True):
        self.use_cache = use_cache
        self.log_usage = log_usage
        self.timeout = float(timeout)
        self.usage = UsageTracker()
        api_key = os.environ.get("FACTCHAT_API_KEY")
        if not api_key:
            raise RuntimeError("FACTCHAT_API_KEY is missing.")
        from openai import OpenAI
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://factchat-cloud.mindlogic.ai/v1/gateway",
            timeout=timeout,
            max_retries=2,
        )

    def _key(self, system: str, user: Any) -> Path:
        blob = json.dumps(
            [system, _canonical_user_for_key(user)],
            ensure_ascii=False, sort_keys=True,
        )
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]
        return CACHE_DIR / f"{digest}.json"

    @staticmethod
    def _usage_from_response(result: Any) -> CallUsage:
        raw = getattr(result, "usage", None)
        if raw is None and isinstance(result, dict):
            raw = result.get("usage")
        if raw is None:
            return CallUsage()
        if isinstance(raw, dict):
            pt = int(
                raw.get("prompt_tokens")
                or raw.get("input_tokens")
                or 0
            )
            ct = int(
                raw.get("completion_tokens")
                or raw.get("output_tokens")
                or 0
            )
            tt = int(raw.get("total_tokens") or (pt + ct))
        else:
            pt = int(
                getattr(raw, "prompt_tokens", 0)
                or getattr(raw, "input_tokens", 0)
                or 0
            )
            ct = int(
                getattr(raw, "completion_tokens", 0)
                or getattr(raw, "output_tokens", 0)
                or 0
            )
            tt = int(getattr(raw, "total_tokens", 0) or (pt + ct))
        return CallUsage(
            prompt_tokens=pt, completion_tokens=ct, total_tokens=tt,
        )

    @staticmethod
    def _text_from_responses(result: Any) -> str:
        text = getattr(result, "output_text", None)
        if isinstance(text, str) and text.strip():
            return text
        output = getattr(result, "output", None)
        if output is None and isinstance(result, dict):
            output = result.get("output")
        if not output:
            return ""
        chunks: list[str] = []
        for item in output:
            content = getattr(item, "content", None)
            if content is None and isinstance(item, dict):
                content = item.get("content")
            if not content:
                continue
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") in ("output_text", "text"):
                        chunks.append(str(part.get("text") or ""))
                else:
                    ptype = getattr(part, "type", None)
                    if ptype in ("output_text", "text"):
                        chunks.append(str(getattr(part, "text", "") or ""))
        return "".join(chunks)

    def _chat_completions(self, system: str, user: Any) -> tuple[str, CallUsage]:
        kwargs: dict[str, Any] = {
            "model": MODEL_ID,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        # FACTCHAT_TEMPERATURE 있으면 고정, 없으면 API 기본값
        raw_t = os.environ.get("FACTCHAT_TEMPERATURE")
        if raw_t is not None and str(raw_t).strip() != "":
            try:
                kwargs["temperature"] = float(raw_t)
            except ValueError:
                pass
        result = self.client.chat.completions.create(**kwargs)
        content = result.choices[0].message.content or ""
        return content, self._usage_from_response(result)

    def _responses_vision(self, system: str, user_parts: list[dict[str, Any]]) -> tuple[str, CallUsage]:
        """Vision via /v1/gateway/responses/ (input_image)."""
        # Flatten chat-style parts → Responses input_image/input_text.
        instruction = ""
        data_url = ""
        for part in user_parts:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                instruction = str(part.get("text") or "")
            elif part.get("type") == "image_url":
                data_url = str((part.get("image_url") or {}).get("url") or "")
        if not data_url:
            raise ValueError("responses vision missing image data_url")
        payload_input = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": instruction},
                    {"type": "input_image", "image_url": data_url},
                ],
            }
        ]
        print(
            f"[factchat] vision transport=responses "
            f"b64_chars={max(0, len(data_url.split(',', 1)[-1]) if ',' in data_url else 0)}",
            file=sys.stderr, flush=True,
        )
        create = getattr(getattr(self.client, "responses", None), "create", None)
        if create is None:
            # Older openai SDK: raw POST through the same base_url.
            import httpx
            base = str(self.client.base_url).rstrip("/")
            headers = {
                "Authorization": f"Bearer {self.client.api_key}",
                "Content-Type": "application/json",
            }
            with httpx.Client(timeout=self.timeout) as http:
                resp = http.post(
                    f"{base}/responses/",
                    headers=headers,
                    json={
                        "model": MODEL_ID,
                        "instructions": system,
                        "input": payload_input,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
            return self._text_from_responses(data), self._usage_from_response(data)
        result = create(
            model=MODEL_ID,
            instructions=system,
            input=payload_input,
        )
        return self._text_from_responses(result), self._usage_from_response(result)

    def _note(self, u: CallUsage) -> None:
        self.usage.add(u)
        if not self.log_usage:
            return
        if u.cached:
            print(
                f"[factchat] cache hit | cum {self.usage.summary_line()}",
                file=sys.stderr, flush=True,
            )
            return
        print(
            f"[factchat] live "
            f"prompt={u.prompt_tokens} completion={u.completion_tokens} "
            f"total={u.total_tokens} | cum {self.usage.summary_line()}",
            file=sys.stderr, flush=True,
        )

    @staticmethod
    def _vision_b64_chars(user: Any) -> int:
        if not isinstance(user, list):
            return 0
        total = 0
        for p in user:
            if isinstance(p, dict) and p.get("type") == "image_url":
                url = str((p.get("image_url") or {}).get("url") or "")
                total += max(0, len(url.split(",", 1)[-1]) if "," in url else 0)
        return total

    def chat(self, system: str, user: Any) -> str:
        path = self._key(system, user)
        if self.use_cache and path.is_file():
            content = json.loads(path.read_text(encoding="utf-8"))["content"]
            self._note(CallUsage(cached=True))
            return content

        is_vision = isinstance(user, list) and any(
            isinstance(p, dict) and p.get("type") == "image_url" for p in user
        )
        transport = vision_transport() if is_vision else "chat"
        b64_chars = self._vision_b64_chars(user) if is_vision else 0
        if is_vision:
            print(
                f"[factchat] vision payload parts={len(user)} "
                f"b64_chars={b64_chars} (~{b64_chars // 1024} KiB) "
                f"transport={transport}",
                file=sys.stderr, flush=True,
            )
            if b64_chars < 1000:
                raise RuntimeError(
                    f"vision user content missing image data (b64_chars={b64_chars})"
                )

        content = ""
        u = CallUsage()
        tried: list[str] = []
        errors: list[str] = []

        def _run(name: str) -> None:
            nonlocal content, u
            tried.append(name)
            if name == "responses":
                content, u = self._responses_vision(system, user)
            else:
                if is_vision:
                    print(
                        "[factchat] vision transport=chat/completions",
                        file=sys.stderr, flush=True,
                    )
                content, u = self._chat_completions(system, user)

        if not is_vision:
            _run("chat")
        elif transport == "chat":
            _run("chat")
        elif transport == "auto":
            try:
                _run("responses")
            except Exception as exc:  # noqa: BLE001 — one paid fallback
                errors.append(f"responses: {type(exc).__name__}: {exc}")
                print(
                    f"[factchat] responses vision failed ({exc}); "
                    f"falling back to chat/completions",
                    file=sys.stderr, flush=True,
                )
                _run("chat")
        else:
            # default: chat (OpenAI-compatible image_url; matches factchat.py)
            _run("chat")

        # Budget against API under-count: add b64 image-tile estimate.
        if is_vision and b64_chars > 0:
            u = apply_vision_token_uplift(u, b64_chars)
            print(
                f"[factchat] vision bill-est "
                f"api_prompt={u.prompt_tokens_api} +img_est={u.image_tokens_est} "
                f"→ prompt={u.prompt_tokens} "
                f"(~{b64_chars // 1024} KiB × "
                f"{os.environ.get('FACTCHAT_VISION_TOKENS_PER_KIB', _DEFAULT_VISION_TOKENS_PER_KIB)} tok/KiB)",
                file=sys.stderr, flush=True,
            )
        else:
            u = CallUsage(
                prompt_tokens=u.prompt_tokens,
                completion_tokens=u.completion_tokens,
                total_tokens=u.total_tokens or (u.prompt_tokens + u.completion_tokens),
                prompt_tokens_api=u.prompt_tokens,
                image_tokens_est=0,
            )

        self._note(u)

        # FactChat may report ~1.5–2.3k API prompt for extract+image even when
        # the model clearly read the picture — do not treat that as a drop.
        if is_vision and u.prompt_tokens_api and u.prompt_tokens_api < 2500:
            print(
                f"[factchat] note: vision prompt_tokens_api={u.prompt_tokens_api} "
                f"(FactChat often under-counts image tiles; not a hard fail) "
                f"transport={transport}",
                file=sys.stderr, flush=True,
            )
        if is_vision and _looks_like_vision_refusal(content):
            msg = (
                f"vision not ingested: model refusal/empty in completion "
                f"(prompt_tokens_api={u.prompt_tokens_api}; tried={tried}; "
                f"transport={transport}; model={MODEL_ID})."
            )
            if errors:
                msg += " prior_errors=" + " | ".join(errors)
            print(f"[factchat] ERROR {msg}", file=sys.stderr, flush=True)
            raise VisionNotIngestedError(msg)

        if self.use_cache:
            CACHE_DIR.mkdir(exist_ok=True)
            path.write_text(
                json.dumps({
                    "content": content,
                    "usage": {
                        "prompt_tokens": u.prompt_tokens,
                        "completion_tokens": u.completion_tokens,
                        "total_tokens": u.total_tokens,
                        "prompt_tokens_api": u.prompt_tokens_api,
                        "image_tokens_est": u.image_tokens_est,
                    },
                    "vision": bool(is_vision),
                    "vision_transport": transport if is_vision else None,
                }, ensure_ascii=False),
                encoding="utf-8",
            )
        return content


def make_backend(mode: Optional[str] = None, **kwargs: Any) -> Backend:
    mode = (mode or os.environ.get("FACTCHAT_MODE", "mock")).lower()
    if mode == "real":
        return RealBackend(**{k: v for k, v in kwargs.items()
                              if k in {"use_cache", "timeout", "log_usage"}})
    if mode in ("dirty", "dirty_mock"):
        return DirtyMockBackend(**{k: v for k, v in kwargs.items()
                                   if k in {"seed", "styles"}})
    return MockBackend(**{k: v for k, v in kwargs.items()
                          if k in {"noise", "simulate_latency", "fail_rate", "seed"}})
