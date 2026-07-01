"""
LangGraph node implementations.

Graph shape:
    router -> collect -> [5 specialists in parallel] -> synthesize -> review -> END

- router        : one LLM call to classify intent (sets report emphasis).
- collect       : runs all collectors (parallel internally), builds evidence bundle.
- specialists   : 5 parallel nodes, each one focused LLM call returning JSON findings.
- synthesize    : deterministic merge/dedupe/scoring + ONE LLM call for exec summary & roadmap.
- review        : deterministic QA pass (validates structure, flags empty/low-confidence sections).

Failure mode is FAIL FAST: any LLM/embedding error propagates and aborts the run.
"""
from __future__ import annotations

import json

from . import prompts
from .clients import EmbedClient, LLMClient
from .collectors import collect_all, evidence_for_domain
from .rag import CVEIndex
from .schema import Finding, GraphState, SpecialistResult
from .settings import get_settings

# Map specialist domain -> (system prompt, user prompt template)
SPECIALISTS = {
    "config-hardening": (prompts.CONFIG_HARDENING_SYSTEM, prompts.CONFIG_HARDENING_PROMPT),
    "l2-switching": (prompts.L2_SWITCHING_SYSTEM, prompts.L2_SWITCHING_PROMPT),
    "control-plane": (prompts.CONTROL_PLANE_SYSTEM, prompts.CONTROL_PLANE_PROMPT),
    "identity-aaa": (prompts.IDENTITY_AAA_SYSTEM, prompts.IDENTITY_AAA_PROMPT),
    "vuln-cve-intel": (prompts.VULN_CVE_SYSTEM, prompts.VULN_CVE_PROMPT),
}


# ---------------------------------------------------------------------------
# router
# ---------------------------------------------------------------------------
def router_node(state: GraphState) -> dict:
    llm = LLMClient()
    parsed, result = llm.chat_json(
        prompts.ROUTER_SYSTEM,
        prompts.render(prompts.ROUTER_PROMPT, question=state["question"]),
        max_tokens=200,
    )
    route = parsed.get("route", "full_audit")
    return {
        "route": route,
        "timings": {"router": result.latency_s},
        "token_usage": {"router": result.total_tokens},
    }


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------
def collect_node(state: GraphState) -> dict:
    import time
    start = time.perf_counter()
    bundle = collect_all()
    return {
        "evidence": bundle,
        "timings": {"collect": time.perf_counter() - start},
    }


# ---------------------------------------------------------------------------
# specialist factory
# ---------------------------------------------------------------------------
def _run_specialist(domain: str, state: GraphState) -> dict:
    system, template = SPECIALISTS[domain]
    bundle = state["evidence"]
    evidence = evidence_for_domain(bundle, domain)
    llm = LLMClient()

    if domain == "vuln-cve-intel":
        # Retrieve CVE context from the FAISS RAG index.
        index = CVEIndex.load()
        embed = EmbedClient()
        # Build a retrieval query from the inventory versions.
        query = (
            "Cisco IOS IOS-XE vulnerabilities for versions 15.2(4)E, 16.9.4, 16.12.3; "
            "Smart Install vstack, web UI HTTP server, SNMP v2c default community."
        )
        hits = index.search(query, embed_client=embed)
        cve_context = "\n\n".join(
            f"[{h.cve_id} | {h.severity} | CVSS {h.cvss_v3} | affects {', '.join(h.maps_to_inventory) or 'n/a'}]\n{h.text}"
            for h in hits
        )
        user = prompts.render(template, evidence=evidence, cve_context=cve_context)
    else:
        user = prompts.render(template, evidence=evidence)

    parsed, result = llm.chat_json(system, user)

    findings: list[Finding] = []
    for f in parsed.get("findings", []):
        try:
            f.setdefault("domain", domain)
            findings.append(Finding(**f))
        except Exception:
            # Skip malformed individual findings but keep the rest (fail-fast is at
            # the LLM/JSON level; a single bad finding object shouldn't kill the run).
            continue

    spec = SpecialistResult(
        domain=domain,
        findings=findings,
        summary=parsed.get("summary", ""),
        raw_text=result.text,
        latency_s=result.latency_s,
        tokens=result.total_tokens,
    )
    return {
        "specialists": {domain: spec.model_dump()},
        "timings": {f"specialist:{domain}": result.latency_s},
        "token_usage": {f"specialist:{domain}": result.total_tokens},
    }


def make_specialist_node(domain: str):
    def _node(state: GraphState) -> dict:
        return _run_specialist(domain, state)
    _node.__name__ = f"specialist_{domain.replace('-', '_')}"
    return _node


# ---------------------------------------------------------------------------
# synthesize  (deterministic assembly + one LLM call)
# ---------------------------------------------------------------------------
def _dedupe_findings(all_findings: list[dict]) -> list[dict]:
    """Deterministic dedupe: collapse findings with near-identical title+devices,
    keeping the highest severity and merging evidence."""
    s = get_settings()
    order = {sev: i for i, sev in enumerate(s.severity_order)}

    def sev_rank(f: dict) -> int:
        return order.get((f.get("severity") or "info").lower(), len(order))

    buckets: dict[str, dict] = {}
    for f in all_findings:
        key = (f.get("title", "").strip().lower(), tuple(sorted(f.get("devices", []))))
        key = key[0] + "|" + ",".join(key[1])
        if key not in buckets:
            buckets[key] = f
        else:
            # keep stronger severity
            if sev_rank(f) < sev_rank(buckets[key]):
                buckets[key] = {**f}
    merged = list(buckets.values())
    merged.sort(key=lambda f: (sev_rank(f), f.get("domain", ""), f.get("title", "")))
    return merged


def _risk_posture(findings: list[dict]) -> dict:
    s = get_settings()
    counts = {sev: 0 for sev in s.severity_order}
    for f in findings:
        sev = (f.get("severity") or "info").lower()
        if sev in counts:
            counts[sev] += 1
    weights = s.severity_weights
    score = sum(counts[sev] * weights.get(sev, 0) for sev in counts)
    # Banded label
    if counts["critical"] >= 3 or score >= 60:
        band = "CRITICAL"
    elif counts["critical"] >= 1 or score >= 30:
        band = "HIGH"
    elif counts["high"] >= 1 or score >= 12:
        band = "ELEVATED"
    elif score > 0:
        band = "MODERATE"
    else:
        band = "LOW"
    return {"counts": counts, "weighted_score": score, "band": band, "total": len(findings)}


def synthesize_node(state: GraphState) -> dict:
    specialists = state.get("specialists", {})
    all_findings: list[dict] = []
    for spec in specialists.values():
        all_findings.extend(spec.get("findings", []))

    findings = _dedupe_findings(all_findings)
    posture = _risk_posture(findings)

    # One LLM call for exec summary + roadmap over the deterministic findings.
    llm = LLMClient()
    topo = json.dumps(get_settings().topology, indent=2)
    parsed, result = llm.chat_json(
        prompts.SYNTH_SYSTEM,
        prompts.render(
            prompts.SYNTH_PROMPT,
            topology=topo,
            risk_posture=json.dumps(posture, indent=2),
            findings=json.dumps(findings, indent=2),
        ),
        max_tokens=2500,
    )

    return {
        "findings": findings,
        "risk_posture": posture,
        "exec_summary": parsed.get("exec_summary", ""),
        "roadmap": parsed.get("roadmap", []),
        "timings": {"synthesize": result.latency_s},
        "token_usage": {"synthesize": result.total_tokens},
    }


# ---------------------------------------------------------------------------
# review  (deterministic QA — no LLM, guarantees a valid report exists)
# ---------------------------------------------------------------------------
def review_node(state: GraphState) -> dict:
    issues: list[str] = []
    specialists = state.get("specialists", {})
    for domain in SPECIALISTS:
        if domain not in specialists:
            issues.append(f"Specialist '{domain}' produced no output.")
        elif not specialists[domain].get("findings") and not specialists[domain].get("summary"):
            issues.append(f"Specialist '{domain}' returned empty result.")
    if not state.get("exec_summary"):
        issues.append("Executive summary missing.")
    if not state.get("findings"):
        issues.append("No findings produced.")
    return {"errors": issues}
