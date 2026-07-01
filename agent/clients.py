"""
OpenAI-compatible HTTP clients for chat completions and embeddings.

Per project requirement, ALL model calls use httpx with SSL verification
DISABLED (verify=False) so self-signed certs on the cloud VM work out of the box.

Failure mode is FAIL FAST: any non-2xx response or malformed payload raises
a clear LLMError / EmbedError so a flaky endpoint never silently corrupts a run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

from .settings import EmbedSettings, LLMSettings, get_settings


def _extract_json_object(text: str) -> str | None:
    """Return the first balanced top-level {...} substring, or None.

    Brace-aware and string-aware (ignores braces inside JSON string literals),
    so it survives models that wrap the JSON object in surrounding prose."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


class LLMError(RuntimeError):
    """Raised when a chat-completion call fails (fail-fast)."""


class EmbedError(RuntimeError):
    """Raised when an embeddings call fails (fail-fast)."""


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_s: float
    model: str


class LLMClient:
    """Minimal OpenAI-compatible /chat/completions client over httpx."""

    def __init__(self, settings: LLMSettings | None = None, verify_ssl: bool | None = None):
        s = get_settings()
        self.cfg = settings or s.llm
        self.verify_ssl = s.verify_ssl if verify_ssl is None else verify_ssl

    def chat(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResult:
        url = f"{self.cfg.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
        }
        if json_mode:
            # Supported by OpenAI + vLLM; harmless if the server ignores it.
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }

        import time
        start = time.perf_counter()
        try:
            with httpx.Client(verify=self.verify_ssl, timeout=self.cfg.timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"HTTP error calling {url}: {exc}") from exc
        latency = time.perf_counter() - start

        if resp.status_code >= 400:
            raise LLMError(
                f"LLM endpoint returned {resp.status_code} from {url}: {resp.text[:500]}"
            )

        try:
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {}) or {}
        except (KeyError, IndexError, json.JSONDecodeError, ValueError) as exc:
            raise LLMError(f"Malformed LLM response from {url}: {exc} :: {resp.text[:500]}") from exc

        if text is None:
            raise LLMError(f"LLM returned empty content from {url}")

        return LLMResult(
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
            latency_s=latency,
            model=self.cfg.model,
        )

    def chat_json(self, system: str, user: str, **kwargs: Any) -> tuple[dict, LLMResult]:
        """Chat call that parses the response as JSON. Fail-fast on bad JSON.

        Smaller (8B) models often wrap JSON in ``` fences or add stray prose even
        in JSON mode, so we (1) strip fences, (2) on failure, extract the outermost
        balanced {...} object. This is tolerance of formatting, not of content."""
        result = self.chat(system, user, json_mode=True, **kwargs)
        text = result.text.strip()

        # 1) strip ```json ... ``` fences if present
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:]
            text = text.strip()

        # 2) direct parse
        try:
            return json.loads(text), result
        except json.JSONDecodeError:
            pass

        # 3) fallback: extract the first balanced top-level JSON object
        extracted = _extract_json_object(text)
        if extracted is not None:
            try:
                return json.loads(extracted), result
            except json.JSONDecodeError:
                pass

        raise LLMError(
            f"LLM did not return valid JSON.\n---\n{result.text[:1000]}"
        )


class EmbedClient:
    """OpenAI-compatible /embeddings client over httpx."""

    def __init__(self, settings: EmbedSettings | None = None, verify_ssl: bool | None = None):
        s = get_settings()
        self.cfg = settings or s.embed
        self.verify_ssl = s.verify_ssl if verify_ssl is None else verify_ssl

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.cfg.base_url}/embeddings"
        payload = {"model": self.cfg.model, "input": texts}
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(verify=self.verify_ssl, timeout=self.cfg.timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise EmbedError(f"HTTP error calling {url}: {exc}") from exc

        if resp.status_code >= 400:
            raise EmbedError(
                f"Embed endpoint returned {resp.status_code} from {url}: {resp.text[:500]}"
            )
        try:
            data = resp.json()
            # OpenAI contract: data is ordered to match input order.
            vectors = [item["embedding"] for item in data["data"]]
        except (KeyError, json.JSONDecodeError, ValueError) as exc:
            raise EmbedError(f"Malformed embed response from {url}: {exc} :: {resp.text[:300]}") from exc
        return vectors

    def detect_dim(self) -> int:
        """Probe the endpoint with a tiny input to discover the vector dimension."""
        vec = self.embed(["dimension probe"])
        return len(vec[0])
