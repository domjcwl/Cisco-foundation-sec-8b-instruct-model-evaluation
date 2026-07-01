"""
On-demand vLLM model-manager proxy (runs ON THE GPU VM).

Goal: load a model into VRAM only when the frontend selects it. The agent always
points at THIS proxy (port 8000). When a request names a model that isn't the one
currently loaded, the proxy stops the running vLLM, launches the requested model
(cold swap), waits until it's healthy, then forwards the request to it.

Because a single 40-48GB GPU can only hold ONE large model at a time, this serves
exactly one backend vLLM at a time on an internal port (default 8100). The small
embedding server runs separately on 8001 and is NOT managed here.

OpenAI-compatible surface exposed to the app:
    GET  /v1/models              -> list configured (loadable) models
    POST /v1/chat/completions    -> ensure model loaded, then proxy
    POST /v1/completions         -> ensure model loaded, then proxy
    GET  /healthz                -> manager liveness + currently-loaded model

Concurrency: the agent fires ~6 requests at once (5 specialists + synthesize).
A single asyncio lock guards model swaps so the first request triggers ONE load
and the other five wait for it — not six competing swaps.

Run (on the VM, inside tmux):
    source ~/ai-stack/venv/bin/activate
    pip install fastapi uvicorn httpx
    python ~/ai-stack/model_manager.py
"""
from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

# ---------------------------------------------------------------------------
# Model registry — the exact `vllm serve` invocation for each loadable model.
# Keys MUST match the model ids the app sends (see agent/settings MODEL_PRESETS
# and your .env). Edit repo ids / flags here to match what you downloaded.
#
# VRAM-fitting flags matter on a ~40GB GPU. All models below are 7-14B and fit
# comfortably (each ≤~16GB in VRAM), so they can use a generous 32K context:
#   - 7-8B (fp16): ~16GB.
#   - 14B AWQ 4-bit: ~9GB.
# ---------------------------------------------------------------------------
BACKEND_PORT = int(os.getenv("MANAGER_BACKEND_PORT", "8100"))
VENV_PY = os.path.expanduser(os.getenv("MANAGER_VENV_PYTHON", "~/ai-stack/venv/bin/python"))

MODELS: dict[str, list[str]] = {
    "fdtn-ai/foundation-sec-8b-instruct": [
        "vllm", "serve", "fdtn-ai/foundation-sec-8b-instruct",
        "--port", str(BACKEND_PORT),
        "--gpu-memory-utilization", "0.85",
        "--max-model-len", "16384",
        "--enforce-eager",
    ],
    # --- General benchmark peers (all fit ~40GB comfortably) ---
    "meta-llama/Llama-3.1-8B-Instruct": [
        "vllm", "serve", "meta-llama/Llama-3.1-8B-Instruct",
        "--port", str(BACKEND_PORT),
        "--gpu-memory-utilization", "0.85",
        "--max-model-len", "32768",
        "--enforce-eager",
    ],
    "Qwen/Qwen2.5-7B-Instruct": [
        "vllm", "serve", "Qwen/Qwen2.5-7B-Instruct",
        "--port", str(BACKEND_PORT),
        "--gpu-memory-utilization", "0.85",
        "--max-model-len", "32768",
        "--enforce-eager",
    ],
    "Qwen/Qwen2.5-14B-Instruct-AWQ": [
        "vllm", "serve", "Qwen/Qwen2.5-14B-Instruct-AWQ",
        "--port", str(BACKEND_PORT),
        # AWQ 4-bit is auto-detected from the repo; no --quantization flag needed.
        "--gpu-memory-utilization", "0.90",
        "--max-model-len", "32768",
        "--enforce-eager",
    ],
    "Qwen/Qwen2.5-Coder-7B-Instruct": [
        "vllm", "serve", "Qwen/Qwen2.5-Coder-7B-Instruct",
        "--port", str(BACKEND_PORT),
        "--gpu-memory-utilization", "0.85",
        "--max-model-len", "32768",
        "--enforce-eager",
    ],
}

LOAD_TIMEOUT_S = int(os.getenv("MANAGER_LOAD_TIMEOUT", "600"))   # max wait for a model to become healthy
BACKEND_URL = f"http://127.0.0.1:{BACKEND_PORT}"

# Environment for the backend vLLM process. We disable FlashInfer's JIT-compiled
# sampler because it needs the CUDA toolkit (nvcc) at runtime, which isn't
# installed (only the driver is). Some models (e.g. Qwen2.5-32B) trigger that
# JIT path and crash at startup with "Could not find nvcc". Forcing the built-in
# (prebuilt) sampler avoids compiling anything on the fly. Harmless for all models.
BACKEND_ENV = {
    **os.environ,
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
_current_model: str | None = None
_proc: subprocess.Popen | None = None
_swap_lock = asyncio.Lock()
_client: httpx.AsyncClient | None = None


def _log(msg: str) -> None:
    print(f"[manager] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _stop_backend() -> None:
    """Stop the running vLLM backend and wait for it to release VRAM."""
    global _proc, _current_model
    if _proc is None:
        return
    _log(f"stopping current backend (model={_current_model}, pid={_proc.pid})")
    try:
        _proc.send_signal(signal.SIGINT)   # graceful
        try:
            _proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _log("graceful stop timed out; killing")
            _proc.kill()
            _proc.wait(timeout=30)
    except ProcessLookupError:
        pass
    _proc = None
    _current_model = None
    # brief pause so CUDA fully releases VRAM before the next load
    time.sleep(5)


async def _wait_healthy() -> bool:
    """Poll the backend /health until it answers or LOAD_TIMEOUT_S elapses."""
    assert _client is not None
    deadline = time.time() + LOAD_TIMEOUT_S
    url = f"{BACKEND_URL}/health"
    while time.time() < deadline:
        try:
            r = await _client.get(url, timeout=5)
            if r.status_code == 200:
                return True
        except (httpx.HTTPError, httpx.ConnectError):
            pass
        await asyncio.sleep(2)
    return False


async def _ensure_loaded(model: str) -> tuple[bool, str]:
    """Make `model` the currently-loaded backend. Returns (ok, error_msg)."""
    global _current_model, _proc

    if model not in MODELS:
        return False, (
            f"Unknown model '{model}'. Configured models: {list(MODELS)}"
        )

    # Fast path: already loaded.
    if _current_model == model and _proc and _proc.poll() is None:
        return True, ""

    # Serialize swaps: concurrent requests for the same model wait for one load.
    async with _swap_lock:
        # Re-check inside the lock (another request may have loaded it).
        if _current_model == model and _proc and _proc.poll() is None:
            return True, ""

        _stop_backend()

        cmd = MODELS[model]
        _log(f"launching: {' '.join(cmd)}")
        # Launch vLLM as a child process (inherits the venv via PATH/python).
        # BACKEND_ENV disables the FlashInfer JIT sampler (needs nvcc, not installed).
        _proc = subprocess.Popen(cmd, env=BACKEND_ENV)
        ok = await _wait_healthy()
        if not ok:
            _log(f"model '{model}' failed to become healthy in {LOAD_TIMEOUT_S}s")
            _stop_backend()
            return False, f"model '{model}' failed to load within {LOAD_TIMEOUT_S}s"

        _current_model = model
        _log(f"model '{model}' is ready")
        return True, ""


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _client
    _client = httpx.AsyncClient(timeout=None)
    _log(f"manager up. backend port={BACKEND_PORT}. models={list(MODELS)}")
    yield
    _stop_backend()
    if _client:
        await _client.aclose()


app = FastAPI(lifespan=_lifespan)


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "loaded_model": _current_model, "configured": list(MODELS)}


@app.get("/v1/models")
async def list_models():
    # OpenAI-compatible model list (everything this manager CAN load).
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "owned_by": "vm-manager"} for m in MODELS],
    }


async def _proxy(path: str, request: Request) -> Response:
    """Ensure the requested model is loaded, then forward the request to vLLM."""
    assert _client is not None
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": {"message": "invalid JSON body"}}, status_code=400)

    model = body.get("model")
    if not model:
        return JSONResponse({"error": {"message": "missing 'model'"}}, status_code=400)

    ok, err = await _ensure_loaded(model)
    if not ok:
        # 503: model couldn't be loaded (bad id, OOM, timeout). Fail-fast upstream.
        return JSONResponse({"error": {"message": err}}, status_code=503)

    # Forward to the backend vLLM (stream-through for completeness).
    upstream = f"{BACKEND_URL}{path}"
    headers = {"Content-Type": "application/json"}
    resp = await _client.post(upstream, json=body, headers=headers, timeout=None)
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    return await _proxy("/v1/chat/completions", request)


@app.post("/v1/completions")
async def completions(request: Request):
    return await _proxy("/v1/completions", request)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("MANAGER_PORT", "8000")))
