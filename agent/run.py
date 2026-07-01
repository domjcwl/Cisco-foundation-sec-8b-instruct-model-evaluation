"""
Run orchestrator — invoke the graph end-to-end, score against ground truth,
assemble the markdown report, and (optionally) persist the run.

Usage:
    python -m agent.run "Run a full campus security audit of all five switches"
    python -m agent.run --no-score "scan the last 12 hours of splunk logs"
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .graph import get_graph
from .metrics import score_run
from .report import assemble_report
from .settings import LLMSettings, get_settings


@dataclass
class RunResult:
    question: str
    route: str
    model_name: str
    report_md: str
    state: dict = field(default_factory=dict)
    metrics: dict | None = None
    elapsed_s: float = 0.0
    timings: dict = field(default_factory=dict)
    token_usage: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "route": self.route,
            "model_name": self.model_name,
            "report_md": self.report_md,
            "metrics": self.metrics,
            "elapsed_s": self.elapsed_s,
            "timings": self.timings,
            "token_usage": self.token_usage,
            "errors": self.errors,
            "findings": self.state.get("findings", []),
            "risk_posture": self.state.get("risk_posture", {}),
            "specialists": self.state.get("specialists", {}),
            "exec_summary": self.state.get("exec_summary", ""),
            "roadmap": self.state.get("roadmap", []),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }


def run_audit(
    question: str,
    *,
    score: bool = True,
    llm_override: LLMSettings | None = None,
    model_label: str | None = None,
) -> RunResult:
    """
    Execute one full analysis run.

    llm_override lets the Streamlit UI point the run at an arbitrary
    OpenAI-compatible endpoint/model without mutating global settings.
    """
    settings = get_settings()

    # Apply optional LLM override globally for this process invocation.
    if llm_override is not None:
        settings.llm = llm_override

    model_name = model_label or settings.llm.model

    graph = get_graph()
    start = time.perf_counter()
    final_state: dict[str, Any] = graph.invoke({"question": question})
    elapsed = time.perf_counter() - start

    metrics = score_run(final_state.get("findings", [])) if score else None

    report_md = assemble_report(
        final_state,
        model_name=model_name,
        route=final_state.get("route", "full_audit"),
        question=question,
        metrics=metrics,
        elapsed_s=elapsed,
    )

    return RunResult(
        question=question,
        route=final_state.get("route", "full_audit"),
        model_name=model_name,
        report_md=report_md,
        state=final_state,
        metrics=metrics,
        elapsed_s=elapsed,
        timings=final_state.get("timings", {}),
        token_usage=final_state.get("token_usage", {}),
        errors=final_state.get("errors", []),
    )


def save_run(result: RunResult, runs_dir: Path | None = None) -> tuple[Path, Path]:
    """Persist a run as both .md (human/compare) and .json (machine/compare)."""
    s = get_settings()
    d = runs_dir or s.path("runs_dir")
    d.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = result.model_name.replace("/", "_").replace(":", "_")
    base = f"{ts}__{safe_model}"
    md_path = d / f"{base}.md"
    json_path = d / f"{base}.json"
    md_path.write_text(result.report_md, encoding="utf-8")
    json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return md_path, json_path


def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Run a campus security audit.")
    ap.add_argument("question", nargs="*", default=[], help="The analysis question.")
    ap.add_argument("--no-score", action="store_true", help="Skip ground-truth scoring.")
    ap.add_argument("--save", action="store_true", help="Persist the run to runs/.")
    args = ap.parse_args()

    question = " ".join(args.question) or "Run a full campus security audit of all five switches and prioritize the risk."
    result = run_audit(question, score=not args.no_score)

    print(result.report_md)
    if args.save:
        md, js = save_run(result)
        print(f"\n[saved] {md}\n[saved] {js}", flush=True)


if __name__ == "__main__":
    _cli()
