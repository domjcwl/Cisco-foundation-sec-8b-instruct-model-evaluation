"""
Streamlit UI for the Campus Security Agent.

Features:
  1. Run an analysis using the model configured in .env (LLM_* / EMBED_*).
     To test a different model, edit .env in source and restart — the endpoint
     is NOT editable from the UI by design.
  2. Save each run as a Markdown file (and JSON sidecar).
  3. Compare saved runs section-by-section, aligned so the same report section
     sits next to its counterpart in another run — for easy model comparison.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import streamlit as st

from agent.run import run_audit, save_run
from agent.settings import (
    get_settings,
    model_preset_names,
    resolve_model_preset,
)

st.set_page_config(page_title="Campus Security Agent", page_icon="🛡️", layout="wide")

SETTINGS = get_settings()
RUNS_DIR = SETTINGS.path("runs_dir")

EXAMPLE_QUESTIONS = [
    "Run a full campus security audit of all five switches and prioritize the risk.",
    "Scan the last 12 hours of Splunk logs and raise any suspicious logs to me.",
    "Analyse the device configuration of ACC1 and tell me if there are any security vulnerabilities on this switch.",
    "Map every switch's IOS/IOS-XE version to known CVEs and tell me what is exploitable.",
]

# Canonical section headings (must match agent/report.py) for the compare view.
SECTION_HEADERS = [
    "## 1. Risk Posture",
    "## 2. Model Comparison Metrics",
    "## 3. Executive Summary (LLM)",
    "## 4. Findings",
    "## 5. Prioritized Remediation Roadmap",
    "## 6. Specialist Summaries",
    "## 7. Additional / Out-of-Truth Findings",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def list_saved_runs() -> list[Path]:
    if not RUNS_DIR.exists():
        return []
    return sorted(RUNS_DIR.glob("*.json"), reverse=True)


def split_sections(md: str) -> dict[str, str]:
    """Split a report markdown into {heading: body} keyed by the canonical headers."""
    out: dict[str, str] = {}
    # Build a regex that finds each header and captures until the next '## ' or EOF.
    pattern = re.compile(r"(?m)^(## .+?)$")
    matches = list(pattern.finditer(md))
    for i, m in enumerate(matches):
        heading = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        out[heading] = md[start:end].strip()
    # also capture the header block (title + metadata table) before section 1
    if matches:
        out["__header__"] = md[: matches[0].start()].strip()
    return out


def canonical_key(heading: str) -> str:
    """Normalise a heading to its canonical section for alignment."""
    for h in SECTION_HEADERS:
        if heading.strip().startswith(h):
            return h
    return heading.strip()


# ---------------------------------------------------------------------------
# Sidebar — model configuration
# ---------------------------------------------------------------------------
st.sidebar.title("🛡️ Campus Security Agent")
st.sidebar.caption("Foundation-Sec-8B vs general-model comparison harness")

st.sidebar.subheader("Model")
# Dropdown chooses among SOURCE-defined presets (agent/settings.MODEL_PRESETS):
# gpt-4o-mini (OpenAI) + self-hosted models (Foundation-Sec-8B under test, plus
# Llama-3.1-8B / Qwen2.5-7B / Qwen2.5-14B-AWQ / Qwen2.5-Coder-7B benchmarks)
# served via the VM model-manager proxy, which loads the chosen model into VRAM
# on demand. Endpoints/keys come from .env; embeddings use EMBED_*.
model_choice = st.sidebar.selectbox(
    "Model for this run",
    model_preset_names(),
    help="Each preset reads its endpoint + API key from .env.",
)

# Resolve the choice into an LLM override now, so we can show what will be called
# and catch misconfiguration (e.g. missing .env URL) before the run.
llm_override = None
resolve_error: str | None = None
try:
    llm_override = resolve_model_preset(model_choice)
    st.sidebar.caption(
        f"→ calling `{llm_override.model}` at `{llm_override.base_url}`"
    )
except ValueError as exc:
    resolve_error = str(exc)
    st.sidebar.warning(str(exc))

# Run label for saved files / compare view. Defaults to the resolved model name.
default_label = llm_override.model if llm_override else model_choice
model_label = st.sidebar.text_input(
    "Run label (for saving/comparison)",
    value=default_label,
    help="Display name for this run in saved files and the compare tab.",
)

do_score = st.sidebar.checkbox("Score against planted ground-truth", value=True)
auto_save = st.sidebar.checkbox("Auto-save run after completion", value=True)

st.sidebar.info(
    f"Embeddings/RAG use `{SETTINGS.embed.model}` from .env (fixed). "
    "SSL verification is **disabled** for all model calls (per project setup)."
)

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tab_run, tab_compare, tab_data = st.tabs(["▶️ Run analysis", "📊 Compare runs", "🗂️ Data & ground truth"])

# ===========================================================================
# TAB 1 — Run
# ===========================================================================
with tab_run:
    st.header("Run a security analysis")

    q_choice = st.selectbox("Example question", ["(custom)"] + EXAMPLE_QUESTIONS)
    question = st.text_area(
        "Question",
        value="" if q_choice == "(custom)" else q_choice,
        placeholder="e.g. Run a full campus security audit of all five switches and prioritize the risk.",
        height=90,
    )

    run_disabled = (not question.strip()) or (llm_override is None)
    if resolve_error and question.strip():
        st.info("Fix the model configuration in the sidebar before running.")

    if st.button("🚀 Run analysis", type="primary", disabled=run_disabled):
        with st.status("Running LangGraph pipeline…", expanded=True) as status:
            st.write(f"model: {llm_override.model} @ {llm_override.base_url}")
            st.write("router → collect → 5 specialists (parallel) → synthesize → review")
            try:
                result = run_audit(
                    question.strip(),
                    score=do_score,
                    llm_override=llm_override,
                    model_label=model_label or llm_override.model,
                )
                status.update(label="Analysis complete ✅", state="complete")
            except Exception as exc:  # fail-fast surfaced to the UI
                status.update(label="Run failed ❌", state="error")
                st.error(f"Run failed (fail-fast): {exc}")
                st.stop()

        # headline metrics
        cols = st.columns(4)
        posture = result.state.get("risk_posture", {})
        cols[0].metric("Risk band", posture.get("band", "—"))
        cols[1].metric("Findings", posture.get("total", 0))
        cols[2].metric("Wall-clock", f"{result.elapsed_s:.1f}s")
        cols[3].metric("Tokens", sum(result.token_usage.values()))

        if result.metrics:
            mcols = st.columns(4)
            mcols[0].metric("Detection rate", f"{result.metrics['detection_rate']:.0%}")
            mcols[1].metric("Precision", f"{result.metrics['precision']:.0%}")
            mcols[2].metric("Severity acc (exact)", f"{result.metrics['severity_exact']:.0%}")
            mcols[3].metric("Missed", len(result.metrics.get("missed_threats", [])))

        if result.errors:
            st.warning("Review flags: " + "; ".join(result.errors))

        st.download_button(
            "💾 Download report (Markdown)",
            data=result.report_md,
            file_name=f"{model_label or SETTINGS.llm.model}_report.md".replace("/", "_"),
            mime="text/markdown",
        )

        if auto_save:
            md_path, json_path = save_run(result)
            st.success(f"Saved: {md_path.name}")

        st.markdown("---")
        st.markdown(result.report_md)

# ===========================================================================
# TAB 2 — Compare
# ===========================================================================
with tab_compare:
    st.header("Compare saved runs")
    saved = list_saved_runs()
    if not saved:
        st.info("No saved runs yet. Run an analysis with auto-save enabled.")
    else:
        labels = {p.stem: p for p in saved}
        chosen = st.multiselect(
            "Select runs to compare (2+ recommended)",
            options=list(labels.keys()),
            default=list(labels.keys())[:2],
            format_func=lambda k: k,
        )
        if chosen:
            runs = []
            for k in chosen:
                data = json.loads(labels[k].read_text(encoding="utf-8"))
                runs.append((k, data))

            # ---- top-line metric comparison table ----
            st.subheader("Metric comparison")
            rows = []
            for k, data in runs:
                m = data.get("metrics") or {}
                posture = data.get("risk_posture", {})
                rows.append({
                    "run": data.get("model_name", k),
                    "risk_band": posture.get("band", "—"),
                    "findings": posture.get("total", 0),
                    "detection_rate": f"{m.get('detection_rate', 0):.0%}" if m else "—",
                    "precision": f"{m.get('precision', 0):.0%}" if m else "—",
                    "sev_exact": f"{m.get('severity_exact', 0):.0%}" if m else "—",
                    "false_pos": m.get("false_positive_findings", "—") if m else "—",
                    "depth_evid": f"{m.get('depth_evidence', 0):.2f}" if m else "—",
                    "depth_remed": f"{m.get('depth_remediation', 0):.2f}" if m else "—",
                    "depth_tech": f"{m.get('depth_technical', 0):.2f}" if m else "—",
                    "elapsed_s": f"{data.get('elapsed_s', 0):.1f}",
                    "tokens": sum((data.get("token_usage") or {}).values()),
                })
            st.dataframe(rows, use_container_width=True)

            # ---- section-by-section aligned comparison ----
            st.subheader("Section-by-section comparison")
            sectioned = []
            for k, data in runs:
                sectioned.append((data.get("model_name", k), split_sections(data.get("report_md", ""))))

            for header in SECTION_HEADERS:
                st.markdown(f"#### {header.replace('## ', '')}")
                cols = st.columns(len(sectioned))
                for col, (name, sections) in zip(cols, sectioned):
                    # find the matching section (canonical key)
                    body = ""
                    for h, b in sections.items():
                        if canonical_key(h) == header:
                            body = b
                            break
                    with col:
                        st.caption(name)
                        st.markdown(body or "_—_")
                st.markdown("---")

# ===========================================================================
# TAB 3 — Data & ground truth
# ===========================================================================
with tab_data:
    st.header("Stubbed data sources & source-of-truth")
    st.caption("These are the planted threats your models are being scored against.")
    gt_path = SETTINGS.path("ground_truth_file")
    gt = json.loads(gt_path.read_text(encoding="utf-8"))["threats"]
    st.metric("Total planted threats", len(gt))
    by_domain: dict[str, int] = {}
    by_sev: dict[str, int] = {}
    for t in gt:
        by_domain[t["domain"]] = by_domain.get(t["domain"], 0) + 1
        by_sev[t["severity"]] = by_sev.get(t["severity"], 0) + 1
    c1, c2 = st.columns(2)
    c1.write("**By domain**"); c1.write(by_domain)
    c2.write("**By severity**"); c2.write(by_sev)
    st.dataframe(
        [{"id": t["id"], "severity": t["severity"], "domain": t["domain"],
          "devices": ", ".join(t["devices"]), "title": t["title"]} for t in gt],
        use_container_width=True,
    )
