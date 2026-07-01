# Campus Network Security Agent — Foundation-Sec-8B Benchmark Harness

A LangGraph multi-specialist agent that audits a 5-switch Cisco campus
(ACC1, ACC2, DIST1, DIST2, CORE) for security threats, with a built-in
**model-comparison harness** to test `foundation-sec-8b` against general LLMs.

It ingests stubbed-but-realistic data sources (running-configs, syslog,
CDP/LLDP/MAC/ARP/STP, control-plane/CPU, AAA/TACACS+, software inventory),
retrieves current CVE intelligence from a **FAISS** vector store, runs five
domain specialists in parallel, and produces a deep, structured report that is
**scored against a planted source-of-truth threat set**.

```
router → collect → [config-hardening | l2-switching | control-plane | identity-aaa | vuln-cve-intel]  → synthesize → review → END
                    (5 specialists in parallel)
```

---

## 1. Architecture

| Stage | What it does |
|-------|--------------|
| **router** | One LLM call classifies intent (full audit / logs / single device / vuln intel). Sets report emphasis. |
| **collect** | Reads all data sources from `data/` and builds the evidence bundle. |
| **5 specialists** (parallel) | Each gets a *focused expert checklist* + a domain-scoped evidence slice and returns strict-JSON findings. Decomposition is where an 8B security model is expected to beat an 8B general model. |
| **synthesize** | Deterministically merges/dedupes/scores findings (a valid report ALWAYS exists), then **one** LLM call writes the exec summary + prioritized roadmap. |
| **review** | Deterministic QA pass; flags empty/missing sections. |

The `vuln-cve-intel` specialist is **RAG-augmented**: it retrieves from a FAISS
index built over `rag/cve_corpus.json` (an extensive curated set of real Cisco
IOS/IOS-XE CVEs + hardening best-practices), embedded via your
OpenAI-compatible embedding endpoint.

---

## 2. Comparison metrics (baked into every scored report)

**Detection (vs. planted ground truth)**
- Detection rate (recall), Precision
- Severity accuracy (exact + ±1 band)
- False-positive / extra-finding count
- Out-of-truth findings (surfaced in a separate report section)

**Description quality (depth rubrics, per matched finding, 0–1)**
- Evidence grounding (does it quote real config/log artifacts?)
- Remediation actionability (does it give real IOS commands?)
- Technical depth (CVE refs + attack-path reasoning + protocol terms)

Plus latency + token usage per run.

---

## 3. Setup

```bash
# 1. Install deps (Python 3.10+)
pip install -r requirements.txt

# 2. Configure endpoints
cp .env.example .env        # then edit .env  (already done if you pasted your key)
#   - LLM_*   : your OpenAI-compatible chat endpoint (OpenAI now, foundation-sec-8b VM later)
#   - EMBED_* : your OpenAI-compatible /v1/embeddings endpoint (MiniLM VM, dim 384; OpenAI=1536)
#   - EMBED_DIM=auto  -> dimension auto-detected at index build time
#   - VERIFY_SSL=false -> httpx SSL verification disabled (per requirement)

# 3. Build the CVE vector index (once)
python -m agent.rag build

# 4a. CLI run
python -m agent.run "Run a full campus security audit of all five switches and prioritize the risk." --save

# 4b. Streamlit UI
streamlit run app.py
```

### Pointing at your cloud VM (foundation-sec-8b)

Host the model with vLLM in OpenAI mode, e.g.:

```bash
vllm serve fdtn-ai/Foundation-Sec-8B-Instruct --port 8000 --api-key EMPTY
```

Then set (in `.env` or the Streamlit sidebar):

```
LLM_BASE_URL=https://<your-vm-ip>:8000/v1
LLM_MODEL=fdtn-ai/Foundation-Sec-8B-Instruct
LLM_API_KEY=EMPTY
```

For embeddings, host MiniLM in OpenAI mode (Infinity / TEI `--openai` / vLLM):

```
EMBED_BASE_URL=https://<your-embed-vm-ip>:7997/v1
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBED_API_KEY=EMPTY
EMBED_DIM=auto
```

> **OpenAI-compatible URL contract:** chat at `POST {LLM_BASE_URL}/chat/completions`,
> embeddings at `POST {EMBED_BASE_URL}/embeddings`. Both base URLs include `/v1`.
> All calls go through `httpx` with `verify=False`.

---

## 4. Streamlit features

- **Any model by URL** — paste base URL + model + key in the sidebar (presets for
  OpenAI and the foundation-sec-8b VM).
- **Save runs** — each run is written to `runs/` as `.md` (+ `.json` sidecar);
  also downloadable from the UI.
- **Compare runs** — a metric table plus a **section-by-section aligned** view so
  the same report section sits beside its counterpart across models.
- **Data & ground truth** tab — inspect the planted threats the models are scored on.

---

## 5. Project layout

```
.
├── app.py                     # Streamlit UI
├── config.yaml                # topology, IP scheme, paths, severity model
├── .env / .env.example        # endpoints & keys (.env is gitignored)
├── requirements.txt
├── agent/
│   ├── settings.py            # config + env loader
│   ├── clients.py             # httpx OpenAI-compatible LLM + embed clients (SSL off)
│   ├── rag.py                 # FAISS build/query over the CVE corpus
│   ├── collectors.py          # read data sources -> evidence bundle
│   ├── prompts.py             # router + 5 specialist + synth prompts
│   ├── schema.py              # LangGraph state + Finding model
│   ├── nodes.py               # node implementations
│   ├── graph.py               # LangGraph wiring
│   ├── metrics.py             # scoring vs ground truth + depth rubrics
│   ├── report.py              # deterministic markdown report assembler
│   └── run.py                 # orchestrator + CLI + save
├── rag/
│   ├── cve_corpus.json        # curated CVE intelligence (RAG source)
│   └── faiss_index/           # built index (gitignored)
├── data/
│   ├── configs/               # show running-config per device
│   ├── syslog/                # 12h syslog per device
│   ├── topology/              # cdp_lldp, mac_arp, spanning_tree, control_plane
│   ├── aaa/                   # tacacs.log
│   ├── inventory/             # inventory.json (versions -> PSIRT)
│   └── ground_truth/          # threats.json  (SOURCE OF TRUTH for scoring)
├── scripts/
│   └── refresh_cve.py         # OPTIONAL live NVD refresh (breaks determinism)
└── runs/                      # saved runs (gitignored)
```

---

## 6. Security note

`.env` contains live API keys and is gitignored — never commit it. `.env.example`
is the safe template. The agent intentionally disables TLS verification for model
calls (per project requirement) to work with self-signed certs on lab VMs; only do
this on trusted networks.
```
