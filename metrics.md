# Comparison Metrics — How Models Are Judged

This document explains how the Campus Security Agent scores and compares the
different LLMs (Foundation-Sec-8B vs. general models like Llama-3.1-8B, Qwen2.5,
gpt-4o-mini) on the same security-audit task.

## The single most important point

**The LLM does NOT judge itself.** Scoring is done **deterministically in Python**
([`agent/metrics.py`](agent/metrics.py) → `score_run()`), not by any model. This
is deliberate:

- If a model graded its own (or a rival's) output, the comparison would be
  circular, non-reproducible, and biased toward whichever model does the grading.
- A code-based scorer gives the **same score for the same findings every time**,
  so two models are compared on identical, objective rules.

So the division of labour is:

| Stage | Who does it | What it produces |
| --- | --- | --- |
| Analysis | **the LLM under test** | a list of security *findings* (JSON) |
| Scoring  | **Python (`score_run`)** | the comparison metrics below |
| Reporting | **Python (`report.py`)** | metrics tables in the run report |

The LLM's job is to *find threats*. The scorer's job is to *check those findings
against the source of truth* and quantify how well the model did.

## The source of truth

Every metric is computed against a hand-authored manifest of deliberately
planted threats: [`data/ground_truth/threats.json`](data/ground_truth/threats.json).
Each threat entry carries:

- `id`, `title`, `domain`, `severity` (the *correct* severity)
- `devices` — which switches it affects
- `match_keywords` — the terms a correct finding should contain

The scorer walks every ground-truth threat and asks: *did the model produce a
finding that matches it?*

## How a finding is matched to a threat

A model finding **matches** a ground-truth threat when BOTH hold
(`_matches_threat()`):

1. **Device overlap** — the finding names at least one of the threat's affected
   devices (or names no device at all, which is tolerated).
2. **Keyword evidence** — the finding's text (title + evidence + impact +
   remediation + CVE refs, lower-cased) contains **either**:
   - **≥ 2** of the threat's `match_keywords`, **or**
   - **≥ 1 "strong" keyword** — a CVE id (`cve-…`), a specific IP, or a highly
     specific token (`vstack`, `smart install`, `no login`, the brute-force
     source IP, etc.). One strong hit is enough because those are unambiguous.

This keyword+device approach is intentionally **model-agnostic**: it rewards a
model for *describing the right problem on the right device*, regardless of
wording, so no model is favoured by phrasing.

> **Matching caveat (know this when reading scores):** the first finding that
> matches a threat is taken (`break`), and matching is keyword-based, so it is a
> proxy, not perfect semantic judgement. It can occasionally miss a correct
> finding worded very differently, or accept a loosely-related one. It is
> consistent across models, which is what matters for *comparison*.

---

## The metrics

Two families: **detection** (did it find the planted threats?) and **depth**
(how good was the write-up of what it found?).

### A. Detection metrics — vs. the source of truth

| Metric | Formula | What it measures |
| --- | --- | --- |
| **Detection rate (recall)** | matched threats ÷ total ground-truth threats | The headline number: what fraction of planted threats the model caught. |
| **Precision** | true-positive findings ÷ all findings | Of everything the model raised, how much was real (not noise/hallucination). |
| **True-positive findings** | count of findings that matched a threat | Signal. |
| **False-positive / extra findings** | total findings − true positives | Findings that matched no planted threat (noise *or* genuine bonus — see below). |
| **Severity accuracy (exact)** | matched findings with the *correct* severity ÷ matched | Did it rate Critical/High/Med/Low correctly? |
| **Severity accuracy (±1 band)** | matched findings within one severity band ÷ matched | A softer version: "High" scored against a "Critical" truth still counts. |

**Recall vs. precision, in plain terms:** recall punishes *missing* real threats;
precision punishes *inventing* fake ones. A model that dumps 100 vague findings
might score high recall but low precision. A cautious model might have high
precision but miss things (low recall). You want both high — that's the real test.

### B. Depth metrics — quality of the write-up (per matched finding, 0.0–1.0)

These are **heuristic rubrics** that reward substance over hand-waving. They are
averaged over the findings that matched a threat.

| Metric | How it's scored (`_depth_for_finding`) |
| --- | --- |
| **Evidence grounding** | +0.4 if the `evidence` field is non-trivial (>20 chars); +0.6 if it quotes a concrete config/log artifact (e.g. `snmp-server`, `transport input`, `vty`, `%…` log tokens, an IP, an interface id). Rewards *citing what it actually saw* over generic claims. |
| **Remediation actionability** | Counts real Cisco IOS command hints in `remediation` (`no …`, `snmp-server`, `ip dhcp snooping`, `aaa …`, `enable secret`, `spanning-tree guard root`, etc.). ~2 concrete commands → full marks. Rewards *fixable* advice over "harden the device". |
| **Technical depth** | 3 equal parts (~0.33 each): cites a CVE/advisory; uses attack-path language (attacker, MITM, lateral, RCE, DoS, escalation…); uses ≥2 protocol terms (SNMP, OSPF, STP, ARP, DHCP, TACACS…). Rewards genuine domain reasoning. |

> **Why heuristic, not LLM-judged:** these rubrics are keyword/pattern based so
> they're deterministic and free. They approximate quality; they don't perfectly
> capture it. If you later want a nuanced "LLM-as-judge" depth score, that would
> be a *separate, optional* pass using a strong reference model (e.g. gpt-4o) as
> an impartial grader — never the model under test grading itself.

### C. Bonus / out-of-truth findings

Findings that matched **no** planted threat are collected separately as
`bonus_findings`. These are dual-natured:

- They may be **genuine extra vulnerabilities** the model spotted that weren't in
  the planted set (a point in the model's favour — real domain skill).
- Or they may be **false positives / hallucinations** (a point against it).

The scorer can't automatically tell which, so it **surfaces them in their own
report section** for you to judge by eye. This directly implements the project
requirement: *"If there are any security vulnerabilities found outside the source
of truth, state them in a separate section."*

---

## Not scored automatically (record manually if you want them)

The project's chosen metric set is detection + depth (above). A few axes worth
noting when comparing models that the scorer does **not** compute:

- **Valid-JSON reliability** — whether the model reliably returns the strict JSON
  the pipeline requires. Smaller models (e.g. Qwen2.5-7B) can fail this; it's a
  real capability difference. Today a hard JSON failure aborts the run (fail-fast),
  so "did the run complete at all" is itself a signal.
- **Latency & token cost** — wall-clock time and tokens per run are captured in
  the run (`elapsed_s`, `token_usage`) and shown in the report header, but are not
  folded into a score. Useful for the practical "is an 8B worth it" question.
- **Consistency** — run the same model 3× and compare; the scorer is
  deterministic, so any variation you see is the *model's* variance, not the
  scorer's.

---

## How to read a comparison

For a fair Foundation-Sec-8B vs. general-model verdict, look at, in order:

1. **Detection rate** — did the security-tuned model catch more planted threats?
2. **Precision** — did it do so without spraying false positives?
3. **Severity accuracy** — did it prioritise correctly (a SOC cares about this)?
4. **Depth scores** — were its findings better-evidenced and more actionable?
5. **Bonus findings** — did it surface real extra issues (skill) or noise?
6. **Did the run even complete** (JSON reliability) and **how fast/cheap** was it.

A specialized 8B model earning its keep should show up as **higher detection +
precision + depth at a similar size** to the general 8B peers — that is exactly
the hypothesis this harness is built to test.
