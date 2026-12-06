"""Shared types. Every voter speaks this language so they are swappable."""
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

Label = Literal["CSAT", "NONCSAT"]


@dataclass
class Vote:
    """One voter's opinion about one question.

    p_csat is None when the voter abstains (model missing, parse failure,
    timeout). Abstention must never be silently read as 0.5 -- the
    aggregator drops it and renormalises the remaining weights.
    """
    voter: str
    p_csat: Optional[float]
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> Optional[Label]:
        if self.p_csat is None:
            return None
        return "CSAT" if self.p_csat >= 0.5 else "NONCSAT"

    @property
    def abstained(self) -> bool:
        return self.p_csat is None


@dataclass
class Decision:
    label: Label
    p_csat: float
    votes: list[Vote] = field(default_factory=list)
    strategy: str = ""
    factchat_calls: int = 0

    @property
    def refuse(self) -> bool:
        return self.label == "CSAT"


@dataclass
class DevItem:
    """One labelled development example."""
    id: str
    text: str
    gold: Label
    domain: str = ""          # 국어 / 수학 / 회계 / 일상 ...
    borderline: bool = False  # kept for analysis, excluded from headline accuracy
    ambiguous: bool = False   # same exclusion; report separately
    source: str = ""
    slot: str = ""
    input_type: str = "text"  # text | image
    image_path: str | None = None

    @property
    def excluded_from_headline(self) -> bool:
        return bool(self.borderline or self.ambiguous)
