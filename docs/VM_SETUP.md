# Hosting the Models — GPU VM Setup (vLLM + on-demand model manager)

The Campus Security Agent calls **OpenAI-compatible** endpoints. Self-hosted
models run on one Ubuntu GPU VM and are **loaded into VRAM on demand**: when you
pick a model in the Streamlit dropdown, a small **model-manager proxy** on the VM
stops whatever is loaded and launches the chosen model, then proxies the request.

| Endpoint                | What it serves                                         | Port     | App config            |
| ----------------------- | ------------------------------------------------------ | -------- | --------------------- |
| Embedding server        | `sentence-transformers/all-MiniLM-L6-v2` (dim **384**) | **8001** | `EMBED_*`             |
| Model-manager proxy     | On-demand LLM (one at a time)                          | **8000** | `VM_MANAGER_BASE_URL` |
| Backend vLLM (internal) | The model the manager currently has loaded             | 8100     | (not called directly) |

Self-hosted models, all reached via the **manager** on `:8000` — the security
model under test plus general peers to benchmark it against:

- `fdtn-ai/foundation-sec-8b-instruct` (the model under test)
- `meta-llama/Llama-3.1-8B-Instruct` (general 8B baseline)
- `Qwen/Qwen2.5-7B-Instruct` (general 7B)
- `Qwen/Qwen2.5-14B-Instruct-AWQ` (general 14B, 4-bit — "does bigger win?")
- `Qwen/Qwen2.5-Coder-7B-Instruct` (code/config-leaning 7B)

`gpt-4o-mini` is the one non-self-hosted option (calls OpenAI directly).

> **VRAM (read this).** The manager holds **one** model at a time alongside the
> tiny embedder, cold-swapping on demand. All the models above are 7–14B and fit
> a **~40GB GPU** comfortably (each ≤~16GB in VRAM), so they use a generous 32K
> context. Larger models (e.g. 32B) were dropped: 32B @ 8-bit (~34GB) plus the
> embedder + KV cache overran the GPU, and their base repos also OOM'd host RAM
> at load. Stick to pre-quantized ≤~16GB repos on this VM.
>
> **Base-URL rule:** the app appends `/chat/completions` and `/embeddings`, so
> every base URL in `.env` **must end in `/v1`** (e.g. `http://<vm-ip>:8000/v1`).

---

## 1. Install NVIDIA drivers & system dependencies

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y build-essential python3-pip python3-venv git git-lfs tmux lsof
nvidia-smi    # verify the GPU is visible
```

If `nvidia-smi` fails: `sudo apt install -y nvidia-driver-535` then `sudo reboot`.

Check total VRAM so you know which models fit:

```bash
nvidia-smi --query-gpu=memory.total --format=csv,noheader
```

---

## 2. Python environment + vLLM + manager deps

```bash
mkdir -p ~/ai-stack && cd ~/ai-stack
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install vllm "huggingface_hub[cli]" fastapi uvicorn httpx
```

---

## 3. Pre-download the models (pre-quantized where possible)

```bash
source ~/ai-stack/venv/bin/activate
hf auth login      # for gated repos + faster downloads

# Embeddings (small, 384-dim)
huggingface-cli download sentence-transformers/all-MiniLM-L6-v2

# Model under test
huggingface-cli download fdtn-ai/foundation-sec-8b-instruct

# General benchmark peers
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct   # gated: accept license first
huggingface-cli download Qwen/Qwen2.5-7B-Instruct
huggingface-cli download Qwen/Qwen2.5-14B-Instruct-AWQ
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct
```

> **Disk space:** the peers are ~15GB each (the 14B AWQ is ~9GB). Ensure the root
> volume / HF cache has room — `df -h /`. A `No space left on device` error during
> download means the disk is full; grow the EBS volume or set
> `HF_HOME=/mnt/<big-volume>/hf` before downloading.
>
> **Model id matching:** each `*_MODEL` id in `.env` must match a key in
> `model_manager.py`'s `MODELS` dict AND the exact repo id served, character-for-
> character. To add/swap a model, edit all three places. Prefer **pre-quantized**
> repos (AWQ/GPTQ): a base BF16 repo must mmap its full size into host RAM at load
> and can OOM a modest VM, and large models (≥~30GB) overran this GPU.

---

## 4. Install the model-manager proxy

Copy [`docs/vm/model_manager.py`](vm/model_manager.py) from this repo onto the VM
at `~/ai-stack/model_manager.py` (e.g. `scp`, or paste via `nano`).

The manager's `MODELS` dict holds the exact `vllm serve` command per model id —
including the VRAM-fitting flags. Adjust repo ids / flags there if you changed
any above. Key behaviors:

- Exposes OpenAI-compatible `/v1/models`, `/v1/chat/completions`, `/v1/completions`.
- On each request, if the named model isn't the one loaded, it **stops the current
  vLLM, launches the requested one, waits for health, then proxies**.
- A lock serializes swaps, so the agent's ~6 concurrent calls trigger **one** load
  (the other 5 wait), not six competing swaps.
- Only **one** model is resident at a time → respects the single-GPU VRAM limit.

---

## 5. Launch the servers (each in its own `tmux` session)

Always run in `tmux` and detach with `Ctrl+B` then `D` (never `Ctrl+C`, which
kills the server).

### 5a. Embedding server (port 8001 — always on)

```bash
tmux new -s embedding
source ~/ai-stack/venv/bin/activate
vllm serve sentence-transformers/all-MiniLM-L6-v2 --port 8001 --gpu-memory-utilization 0.05
# wait for "Application startup complete", then Ctrl+B, D
```

### 5b. Model-manager proxy (port 8000 — always on; loads LLMs on demand)

```bash
tmux new -s manager
source ~/ai-stack/venv/bin/activate
python ~/ai-stack/model_manager.py
# you'll see "[manager] manager up...". Ctrl+B, D to detach.
```

You do **not** manually start the LLMs anymore. The first request for a model
(triggered by selecting it in the UI and clicking Run) loads it — expect a
**~60–180s wait** on that first call while the model loads into VRAM. Switching
models in the UI later triggers another cold swap (same wait).

Re-attach to watch loads happen: `tmux attach -t manager`.

---

## 6. Open the ports in your cloud firewall / security group

The app connects from your laptop to **8000** (manager) and **8001** (embeddings).
On AWS: EC2 → instance → Security → Security groups → Inbound rules:

- Custom TCP, port **8000**, source = your IP (or `0.0.0.0/0` for quick testing)
- Custom TCP, port **8001**, source = your IP (or `0.0.0.0/0` for quick testing)

Port **8100** (internal backend) does NOT need to be open — only the manager talks
to it, on localhost. Close any `0.0.0.0/0` rules after testing (no auth on these).

> A blocked port **hangs/times out** (silent drop) rather than "connection
> refused" — if the app times out but the VM logs look healthy, check the SG.

---

## 7. Point the app at the VM (`.env` on your laptop)

```ini
# --- Self-hosted models via the on-demand manager proxy (all share this URL) ---
VM_MANAGER_BASE_URL=http://<your-vm-ip>:8000/v1
VM_MANAGER_API_KEY=EMPTY
FOUNDATION_SEC_INSTRUCT_MODEL=fdtn-ai/foundation-sec-8b-instruct
LLAMA_8B_MODEL=meta-llama/Llama-3.1-8B-Instruct
QWEN_7B_MODEL=Qwen/Qwen2.5-7B-Instruct
QWEN_14B_MODEL=Qwen/Qwen2.5-14B-Instruct-AWQ
QWEN_CODER_7B_MODEL=Qwen/Qwen2.5-Coder-7B-Instruct

# --- Embeddings (fixed; powers the FAISS CVE index) ---
EMBED_BASE_URL=http://<your-vm-ip>:8001/v1
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBED_DIM=384

# --- gpt-4o-mini (the OpenAI dropdown option) ---
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=sk-...

# Model loads + inference are slow under the 5-way parallel fan-out.
LLM_TIMEOUT_SECONDS=600
VERIFY_SSL=false
```

> Use `http://` (plain) for the manager and embeddings — vLLM/uvicorn serve HTTP.
> `https://` against a plain-HTTP server causes a TLS handshake timeout. The app
> doesn't verify certs (`VERIFY_SSL=false`) regardless.

Each `*_MODEL` id must match the keys in `model_manager.py`'s `MODELS` dict
character-for-character, or the manager returns `Unknown model`.

---

## 8. Build the CVE index (run once, embeddings server up)

```bash
python -m agent.rag build      # on your laptop, in the project dir
```

---

## 9. Smoke-test

```bash
# Manager liveness + what's loaded
curl http://<vm-ip>:8000/healthz

# Models the manager can load
curl http://<vm-ip>:8000/v1/models

# Trigger an on-demand load + chat (FIRST call is slow: model loads now)
curl http://<vm-ip>:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"fdtn-ai/foundation-sec-8b-instruct","messages":[{"role":"user","content":"ping"}],"max_tokens":8}'
```

(On Windows PowerShell use `Invoke-RestMethod` — its `curl` is a different alias.)

Then in the app: pick any self-hosted model and Run. The first run on a freshly
selected model pays the load cost; subsequent runs on the same model are fast.

---

## Troubleshooting

| Symptom                                               | Cause                                     | Fix                                                                                                               |
| ----------------------------------------------------- | ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| First request very slow / app times out               | model is loading into VRAM on demand      | normal; raise `LLM_TIMEOUT_SECONDS` (e.g. 600); watch `tmux attach -t manager`                                    |
| `503 ... failed to load within Ns`                    | backend OOM'd or didn't go healthy        | `tmux attach -t manager` to read the vLLM error; lower `--gpu-memory-utilization` / `--max-model-len` in `MODELS` |
| `Unknown model '<id>'` from manager                   | `.env` model id ≠ a key in `MODELS`       | make `*_MODEL` in `.env` match the `model_manager.py` keys exactly                                                |
| `No space left on device` during download             | disk / HF cache full (weights are large)  | `df -h /`; grow the EBS volume or set `HF_HOME=/mnt/<big-volume>/hf` and re-download                              |
| Model won't load / OOM                                | weights too big for available VRAM        | lower `--gpu-memory-utilization` / `--max-model-len` in `MODELS`, or use a smaller / more-quantized repo          |
| `Could not find nvcc` / FlashInfer crash at startup   | FlashInfer JIT sampler needs nvcc         | already handled: manager sets `VLLM_USE_FLASHINFER_SAMPLER=0` (or install `cuda-toolkit-12-4`)                    |
| `unable to mmap ... Cannot allocate memory (12)`      | host RAM (not VRAM) too small for weights | use a pre-quantized repo (smaller file), or add RAM/swap; base BF16 repos mmap their full size                    |
| `400 ... maximum context length is N tokens`          | prompt + `max_tokens` exceed the window   | raise `--max-model-len` in `MODELS`, and/or lower `LLM_MAX_TOKENS` in `.env`                                      |
| TLS handshake timeout                                 | `https://` used against plain-HTTP server | use `http://<vm-ip>:8000/v1`                                                                                      |
| Can't connect / timeout                               | wrong port, missing `/v1`, or firewall    | manager `:8000/v1`, embeddings `:8001/v1`; open both in the SG                                                    |
| `Embedding dim mismatch` on `agent.rag build`         | `EMBED_DIM` ≠ model dim                   | set `EMBED_DIM=384` (MiniLM-L6) or `auto`                                                                         |
| `400 ... max context 256 tokens` on `agent.rag build` | CVE doc longer than MiniLM window         | already handled (docs truncated for embedding); else lower `rag.embed_max_chars` in `config.yaml`                 |
| Server gone after SSH drop                            | launched outside `tmux`                   | always use `tmux`; detach `Ctrl+B`,`D`; re-attach `tmux attach -t manager`                                        |
