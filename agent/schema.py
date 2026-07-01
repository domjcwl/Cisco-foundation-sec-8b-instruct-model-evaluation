"""
Typed state + data models for the LangGraph pipeline.

A Finding is the atomic unit of analysis output. Specialists return lists of
Findings (as JSON); synthesize assembles them into a report deterministically.
"""
from __future__ import annotations

from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, Field

SEVERITIES = ["critical", "high", "medium", "low", "info"]


class Finding(BaseModel):
    """One security finding from a specialist."""
    title: str
    severity: str = Field(description="critical | high | medium | low | info")
    domain: str
    devices: list[str] = Field(default_factory=list)
    evidence: str = Field(description="Concrete evidence: config line, log entry, table row.")
    impact: str = Field(description="What an attacker can do / business impact.")
    remediation: str = Field(description="Concrete remediation, ideally exact IOS commands.")
    cve_refs: list[str] = Field(default_factory=list)
    confidence: str = Field(default="medium", description="high | medium | low")

    def norm_severity(self) -> str:
        s = (self.severity or "").strip().lower()
        return s if s in SEVERITIES else "info"


class SpecialistResult(BaseModel):
    domain: str
    findings: list[Finding] = Field(default_factory=list)
    summary: str = ""
    raw_text: str = ""           # raw model output (for debugging/depth audit)
    latency_s: float = 0.0
    tokens: int = 0
    error: str | None = None


def _merge_dict(a: dict, b: dict) -> dict:
    """Reducer: merge specialist results keyed by domain (parallel-safe)."""
    out = dict(a or {})
    out.update(b or {})
    return out


def _merge_list(a: list, b: list) -> list:
    return (a or []) + (b or [])


class GraphState(TypedDict, total=False):
    """LangGraph shared state. Parallel nodes use reducer-annotated keys."""
    # input
    question: str
    route: str                              # router decision

    # collected evidence (one collector node writes this)
    evidence: dict[str, Any]

    # specialist outputs — merged across parallel specialist nodes
    specialists: Annotated[dict[str, dict], _merge_dict]

    # synthesis / report
    findings: list[dict]                    # deterministic merged + deduped findings
    risk_posture: dict                      # counts + weighted score
    exec_summary: str                       # LLM exec summary
    roadmap: list[dict]                     # prioritized remediation roadmap
    report_md: str                          # final assembled markdown
    metrics: dict                           # scoring vs ground truth (optional)

    # bookkeeping
    timings: Annotated[dict, _merge_dict]
    token_usage: Annotated[dict, _merge_dict]
    errors: Annotated[list, _merge_list]
