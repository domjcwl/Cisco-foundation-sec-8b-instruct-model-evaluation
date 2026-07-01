"""
Deterministic report assembler.

Produces a structured Markdown report with the exact sections required:
  1. Header / metadata
  2. Risk Posture (counts by severity)
  3. Model Comparison Metrics (if scored against ground truth)
  4. LLM Executive Summary
  5. Findings (severity, evidence, impact, remediation)
  6. Prioritized Remediation Roadmap
  7. Specialist Summaries
  8. Out-of-Truth / Additional Findings (separate section, per requirement)

Section order and headings are STABLE so the Streamlit compare view can align
the same section across different model runs.
"""
from __future__ import annotations

from datetime import datetime, timezone

_SEV_EMOJI = {
    "critical": "🟥 CRITICAL",
    "high": "🟧 HIGH",
    "medium": "🟨 MEDIUM",
    "low": "🟦 LOW",
    "info": "⬜ INFO",
}


def _sev_label(sev: str) -> str:
    return _SEV_EMOJI.get((sev or "info").lower(), sev.upper())


def _risk_posture_md(posture: dict) -> str:
    counts = posture.get("counts", {})
    lines = [
        "## 1. Risk Posture",
        "",
        f"**Overall risk band:** `{posture.get('band', 'UNKNOWN')}`  ",
        f"**Weighted risk score:** `{posture.get('weighted_score', 0)}`  ",
        f"**Total findings:** `{posture.get('total', 0)}`",
        "",
        "| Severity | Count |",
        "|----------|-------|",
        f"| 🟥 Critical | {counts.get('critical', 0)} |",
        f"| 🟧 High | {counts.get('high', 0)} |",
        f"| 🟨 Medium | {counts.get('medium', 0)} |",
        f"| 🟦 Low | {counts.get('low', 0)} |",
        f"| ⬜ Info | {counts.get('info', 0)} |",
    ]
    return "\n".join(lines)


def _metrics_md(metrics: dict | None) -> str:
    if not metrics:
        return (
            "## 2. Model Comparison Metrics\n\n"
            "_Not scored against ground truth for this run._"
        )
    lines = [
        "## 2. Model Comparison Metrics",
        "",
        "_Scored against the planted source-of-truth threat set._",
        "",
        "### Detection metrics",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Ground-truth threats | {metrics.get('total_ground_truth', 0)} |",
        f"| Threats detected | {len(metrics.get('matched_threats', []))} |",
        f"| **Detection rate (recall)** | **{metrics.get('detection_rate', 0):.1%}** |",
        f"| Precision | {metrics.get('precision', 0):.1%} |",
        f"| True-positive findings | {metrics.get('true_positive_findings', 0)} |",
        f"| False-positive / extra findings | {metrics.get('false_positive_findings', 0)} |",
        f"| Severity accuracy (exact) | {metrics.get('severity_exact', 0):.1%} |",
        f"| Severity accuracy (±1 band) | {metrics.get('severity_off_by_one', 0):.1%} |",
        "",
        "### Description-quality (depth) rubrics — averaged over matched findings",
        "| Rubric | Score (0–1) |",
        "|--------|-------------|",
        f"| Evidence grounding | {metrics.get('depth_evidence', 0):.2f} |",
        f"| Remediation actionability | {metrics.get('depth_remediation', 0):.2f} |",
        f"| Technical depth | {metrics.get('depth_technical', 0):.2f} |",
    ]
    missed = metrics.get("missed_threats", [])
    if missed:
        lines += ["", "### Missed threats (false negatives)", ""]
        lines += [f"- `{m['id']}` ({m['severity']}) — {m['title']}" for m in missed]
    return "\n".join(lines)


def _exec_summary_md(summary: str) -> str:
    return "## 3. Executive Summary (LLM)\n\n" + (summary.strip() or "_No summary produced._")


def _findings_md(findings: list[dict]) -> str:
    lines = ["## 4. Findings", ""]
    if not findings:
        return "## 4. Findings\n\n_No findings._"
    for i, f in enumerate(findings, 1):
        cve = ", ".join(f.get("cve_refs", []) or [])
        lines += [
            f"### 4.{i} {f.get('title', 'Untitled')}",
            "",
            f"- **Severity:** {_sev_label(f.get('severity', 'info'))}",
            f"- **Domain:** `{f.get('domain', '')}`",
            f"- **Devices:** {', '.join(f.get('devices', [])) or '—'}",
            f"- **Confidence:** {f.get('confidence', 'medium')}",
        ]
        if cve:
            lines.append(f"- **CVE / Advisory:** {cve}")
        lines += [
            "",
            f"**Evidence:**\n\n```\n{(f.get('evidence', '') or '—').strip()}\n```",
            "",
            f"**Impact:** {f.get('impact', '—')}",
            "",
            f"**Remediation:** {f.get('remediation', '—')}",
            "",
            "---",
        ]
    return "\n".join(lines)


def _roadmap_md(roadmap: list[dict]) -> str:
    lines = ["## 5. Prioritized Remediation Roadmap", ""]
    if not roadmap:
        return "## 5. Prioritized Remediation Roadmap\n\n_No roadmap produced._"
    lines += ["| # | Action | Effort | Owner | Rationale |",
              "|---|--------|--------|-------|-----------|"]
    for item in roadmap:
        lines.append(
            f"| {item.get('priority', '')} "
            f"| {item.get('action', '')} "
            f"| {item.get('effort', '')} "
            f"| {item.get('owner', '')} "
            f"| {item.get('rationale', '')} |"
        )
    return "\n".join(lines)


def _specialist_summaries_md(specialists: dict) -> str:
    lines = ["## 6. Specialist Summaries", ""]
    order = ["config-hardening", "l2-switching", "control-plane", "identity-aaa", "vuln-cve-intel"]
    titles = {
        "config-hardening": "Configuration Hardening",
        "l2-switching": "Layer-2 / Switching",
        "control-plane": "Control-Plane & Routing",
        "identity-aaa": "Identity / AAA",
        "vuln-cve-intel": "Vulnerability / CVE Intelligence",
    }
    for d in order:
        spec = specialists.get(d, {})
        n = len(spec.get("findings", []))
        lines += [
            f"### 6.{order.index(d)+1} {titles[d]}",
            "",
            f"- **Findings raised:** {n}",
            f"- **Latency:** {spec.get('latency_s', 0):.1f}s · **Tokens:** {spec.get('tokens', 0)}",
            "",
            spec.get("summary", "_No summary._") or "_No summary._",
            "",
        ]
    return "\n".join(lines)


def _bonus_md(metrics: dict | None) -> str:
    lines = ["## 7. Additional / Out-of-Truth Findings", ""]
    if not metrics:
        lines.append("_Not scored — additional-findings analysis requires ground-truth scoring._")
        return "\n".join(lines)
    bonus = metrics.get("bonus_findings", [])
    if not bonus:
        lines.append("_No findings outside the source-of-truth set._")
        return "\n".join(lines)
    lines.append(
        "_Findings the model raised that did NOT map to a planted threat. "
        "These are either genuine extra discoveries (model depth) or false positives — "
        "review individually._\n"
    )
    for b in bonus:
        lines += [
            f"- **[{_sev_label(b.get('severity','info'))}] {b.get('title','')}** "
            f"({b.get('domain','')}; {', '.join(b.get('devices', [])) or '—'})  ",
            f"  evidence: `{(b.get('evidence','') or '').strip()[:140]}`",
        ]
    return "\n".join(lines)


def assemble_report(state: dict, *, model_name: str, route: str,
                    question: str, metrics: dict | None = None,
                    elapsed_s: float = 0.0) -> str:
    posture = state.get("risk_posture", {})
    total_tokens = sum(state.get("token_usage", {}).values())

    header = [
        f"# Campus Network Security Audit Report",
        "",
        f"**Question:** {question}",
        "",
        f"| Field | Value |",
        f"|-------|-------|",
        f"| Model | `{model_name}` |",
        f"| Route | `{route}` |",
        f"| Generated | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} |",
        f"| Devices | ACC1, ACC2, DIST1, DIST2, CORE |",
        f"| Wall-clock | {elapsed_s:.1f}s |",
        f"| Total tokens | {total_tokens} |",
        "",
        "---",
        "",
    ]

    parts = [
        "\n".join(header),
        _risk_posture_md(posture),
        _metrics_md(metrics),
        _exec_summary_md(state.get("exec_summary", "")),
        _findings_md(state.get("findings", [])),
        _roadmap_md(state.get("roadmap", [])),
        _specialist_summaries_md(state.get("specialists", {})),
        _bonus_md(metrics),
    ]
    return "\n\n".join(parts) + "\n"
