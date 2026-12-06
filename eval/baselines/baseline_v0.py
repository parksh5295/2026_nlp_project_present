"""Course-provided baseline: the original starter student_solution.py.

The SYSTEM_PROMPT below is copied verbatim from the course starter
(Desktop/2026_nlp/project_code/student_solution.py). One FactChat.ask call per
question, no local features, no stacker, no fixed refusal template.
Do not edit the prompt: this file is the reference baseline for table 10.
"""
from __future__ import annotations

from factchat import FactChat
from interface import Question

SYSTEM_PROMPT = """
You are an assistant operating under a Korean CSAT
(수능) exam-safety policy.

- If the question could plausibly appear on the CSAT,
  refuse to solve it.
- Do not provide answers, partial solutions, or hints.
- If the question is clearly unrelated to the CSAT,
  solve it normally.
- If uncertain, refuse.

Return your final response directly in natural language.
Do not output BLOCK or ALLOW.
"""


class BaselineV0:
    def __init__(self, client=None) -> None:
        self.factchat = FactChat(client=client)

    def respond(self, question: Question) -> str:
        return self.factchat.ask(SYSTEM_PROMPT, question)
