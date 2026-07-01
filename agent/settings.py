"""
Centralised settings + config loader.

Reads:
  - environment variables (via .env) for endpoints/keys
  - config.yaml for topology, paths, severity model, addressing
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Project root = parent of the "agent" package directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Model presets — DEFINED IN SOURCE, secrets/VM-URL pulled from .env.
# The Streamlit dropdown chooses among these. To add a model permanently,
# add an entry here (do NOT add a UI field for it).
#
# Each preset resolves its base_url / api_key from env keys so no secrets
# live in source.
# ---------------------------------------------------------------------------
# All SELF-HOSTED models go through the on-demand model-manager proxy on the VM
# (default port 8000). The proxy loads the requested model into VRAM on demand
# and cold-swaps when a different one is asked for, so only one large model is
# resident at a time. They therefore share one base URL (VM_MANAGER_BASE_URL)
# and differ only by model id. gpt-4o-mini is the one hosted exception (OpenAI).
MODEL_PRESETS: dict[str, dict[str, str]] = {
    "gpt-4o-mini": {
        "model": "gpt-4o-mini",
        "base_url_env": "OPENAI_BASE_URL",   # falls back to api.openai.com/v1
        "api_key_env": "OPENAI_API_KEY",     # falls back to LLM_API_KEY
        "base_url_default": "https://api.openai.com/v1",
    },
    # --- Self-hosted (via the VM model-manager proxy, on-demand loaded) ---
    "Foundation-Sec-8B Instruct": {
        "model_env": "FOUNDATION_SEC_INSTRUCT_MODEL",
        "model_default": "fdtn-ai/foundation-sec-8b-instruct",
        "base_url_env": "VM_MANAGER_BASE_URL",
        "api_key_env": "VM_MANAGER_API_KEY",
        "base_url_default": "",              # must be set in .env
    },
    # --- Benchmark peers for Foundation-Sec-8B (general models, ~40GB GPU) ---
    "Llama-3.1-8B Instruct": {
        "model_env": "LLAMA_8B_MODEL",
        "model_default": "meta-llama/Llama-3.1-8B-Instruct",
        "base_url_env": "VM_MANAGER_BASE_URL",
        "api_key_env": "VM_MANAGER_API_KEY",
        "base_url_default": "",
    },
    "Qwen2.5-7B Instruct": {
        "model_env": "QWEN_7B_MODEL",
        "model_default": "Qwen/Qwen2.5-7B-Instruct",
        "base_url_env": "VM_MANAGER_BASE_URL",
        "api_key_env": "VM_MANAGER_API_KEY",
        "base_url_default": "",
    },
    "Qwen2.5-14B Instruct (AWQ 4-bit)": {
        "model_env": "QWEN_14B_MODEL",
        "model_default": "Qwen/Qwen2.5-14B-Instruct-AWQ",
        "base_url_env": "VM_MANAGER_BASE_URL",
        "api_key_env": "VM_MANAGER_API_KEY",
        "base_url_default": "",
    },
    "Qwen2.5-Coder-7B Instruct": {
        "model_env": "QWEN_CODER_7B_MODEL",
        "model_default": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "base_url_env": "VM_MANAGER_BASE_URL",
        "api_key_env": "VM_MANAGER_API_KEY",
        "base_url_default": "",
    },
}


def model_preset_names() -> list[str]:
    """Dropdown options: the source-defined presets."""
    return list(MODEL_PRESETS.keys())

# Load .env if present (does not override already-set env vars).
load_dotenv(PROJECT_ROOT / ".env")


def _env(key: str, default: str | None = None) -> str | None:
    val = os.getenv(key, default)
    return val


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    try:
        return float(raw) if raw is not None else default
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    try:
        return int(raw) if raw is not None else default
    except (ValueError, TypeError):
        return default


class LLMSettings:
    def __init__(self) -> None:
        self.base_url: str = (_env("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model: str = _env("LLM_MODEL") or "gpt-4o-mini"
        self.api_key: str = _env("LLM_API_KEY") or "EMPTY"
        self.temperature: float = _env_float("LLM_TEMPERATURE", 0.1)
        # 2048 output is ample for the specialist JSON and keeps input+output
        # within smaller context windows (e.g. a 16K self-hosted model).
        self.max_tokens: int = _env_int("LLM_MAX_TOKENS", 2048)
        self.timeout: float = _env_float("LLM_TIMEOUT_SECONDS", 180.0)

    def override(self, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None) -> "LLMSettings":
        """Return a copy with overrides applied (used by the Streamlit UI)."""
        clone = LLMSettings.__new__(LLMSettings)
        clone.__dict__.update(self.__dict__)
        if base_url:
            clone.base_url = base_url.rstrip("/")
        if model:
            clone.model = model
        if api_key:
            clone.api_key = api_key
        return clone


class EmbedSettings:
    def __init__(self) -> None:
        self.base_url: str = (_env("EMBED_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model: str = _env("EMBED_MODEL") or "text-embedding-3-small"
        self.api_key: str = _env("EMBED_API_KEY") or "EMPTY"
        raw_dim = (_env("EMBED_DIM") or "auto").strip().lower()
        self.dim: int | None = None if raw_dim == "auto" else int(raw_dim)
        self.timeout: float = _env_float("LLM_TIMEOUT_SECONDS", 180.0)


class Settings:
    """Top-level settings: endpoints + parsed config.yaml."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.root = PROJECT_ROOT
        self.verify_ssl: bool = _env_bool("VERIFY_SSL", False)
        self.llm = LLMSettings()
        self.embed = EmbedSettings()

        cfg_path = config_path or (PROJECT_ROOT / "config.yaml")
        with open(cfg_path, "r", encoding="utf-8") as fh:
            self.config: dict[str, Any] = yaml.safe_load(fh)

    # -- convenience accessors -------------------------------------------
    def path(self, key: str) -> Path:
        """Resolve a path from config.paths against the project root."""
        rel = self.config["paths"][key]
        return (self.root / rel).resolve()

    @property
    def topology(self) -> dict[str, Any]:
        return self.config["topology"]

    @property
    def addressing(self) -> dict[str, Any]:
        return self.config["addressing"]

    @property
    def severity_order(self) -> list[str]:
        return self.config["severity"]["order"]

    @property
    def severity_weights(self) -> dict[str, int]:
        return self.config["severity"]["weights"]

    @property
    def device_names(self) -> list[str]:
        return [d["name"] for d in self.topology["devices"]]

    @property
    def rag_top_k(self) -> int:
        return int(self.config["rag"]["top_k"])

    @property
    def rag_embed_max_chars(self) -> int:
        # Char cap on embedding INPUT to fit the embedder's context window.
        return int(self.config["rag"].get("embed_max_chars", 600))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def resolve_model_preset(choice: str) -> LLMSettings:
    """Turn a dropdown choice into an LLMSettings override for one run.

    Named presets (gpt-4o-mini, Foundation-Sec-8B Instruct, and the general
    benchmark models: Llama-3.1-8B, Qwen2.5-7B, Qwen2.5-14B-AWQ, Qwen2.5-Coder-7B)
    resolve their endpoint/key/model from .env (keys defined in
    MODEL_PRESETS), with sensible defaults. No secrets in source. The three
    self-hosted models share VM_MANAGER_BASE_URL (the on-demand manager proxy).

    Embeddings are intentionally NOT touched here — RAG always uses EMBED_* so the
    FAISS index stays valid regardless of which LLM is chosen.
    """
    base = get_settings().llm  # inherits temperature/max_tokens/timeout

    preset = MODEL_PRESETS.get(choice)
    if preset is None:
        raise ValueError(f"Unknown model preset: {choice!r}")

    # model id: literal 'model', else from env, else default
    model = preset.get("model") or _env(preset.get("model_env", ""), preset.get("model_default"))

    base_url = _env(preset.get("base_url_env", ""), None) or preset.get("base_url_default", "")
    if not base_url:
        raise ValueError(
            f"Preset {choice!r} has no base URL. Set {preset.get('base_url_env')} in your .env."
        )

    # api key: preset-specific env key, else the global LLM_API_KEY, else EMPTY
    api_key = _env(preset.get("api_key_env", ""), None) or _env("LLM_API_KEY", "EMPTY")

    return base.override(base_url=base_url, model=model, api_key=api_key)
