"""Model providers. Standard library only.

- ``Ollama``: a local Ollama server (``/api/chat``).
- ``OpenAICompatible``: anything speaking ``/v1/chat/completions`` (llama.cpp
  server, vLLM, LM Studio, Ollama's ``/v1``, or a hosted API).
- ``Simulated`` (in simulate.py): a seeded stand-in used to test and calibrate
  the gate without a GPU.

Every provider returns a ``Completion`` with token counts and latency, which is
what the tracer records.
"""
from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class Completion:
    text: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    meta: dict = field(default_factory=dict)


class ProviderError(RuntimeError):
    pass


def _post(url: str, body: dict, headers: dict, timeout: float, retries: int = 2) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429 or attempt == retries:
                raise ProviderError(f"HTTP {e.code} from {url}: {e.read()[:200]!r}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == retries:
                raise ProviderError(f"cannot reach {url}: {e}") from None
        time.sleep(min(8.0, 0.5 * 2 ** attempt) * random.uniform(0.5, 1.5))
    raise AssertionError("unreachable")


class Ollama:
    name = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout: float = 300):
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout

    def complete(self, messages: list[dict], temperature: float = 0.0, seed: int | None = None,
                 max_tokens: int | None = None, json_mode: bool = False) -> Completion:
        opts = {"temperature": temperature}
        if seed is not None:
            opts["seed"] = seed
        if max_tokens:
            opts["num_predict"] = max_tokens
        body = {"model": self.model, "messages": messages, "stream": False, "options": opts}
        if json_mode:
            body["format"] = "json"
        t0 = time.perf_counter()
        r = _post(f"{self.base_url}/api/chat", body, {}, self.timeout)
        ms = (time.perf_counter() - t0) * 1000
        return Completion(r["message"]["content"], r.get("model", self.model), r.get("prompt_eval_count", 0),
                          r.get("eval_count", 0), ms,
                          {"load_ms": r.get("load_duration", 0) / 1e6, "eval_ms": r.get("eval_duration", 0) / 1e6})


class OpenAICompatible:
    name = "openai-compatible"

    def __init__(self, model: str, base_url: str, api_key_env: str | None = None, timeout: float = 300):
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout
        self.api_key = os.environ.get(api_key_env, "").strip() if api_key_env else ""

    def complete(self, messages, temperature=0.0, seed=None, max_tokens=None, json_mode=False) -> Completion:
        body = {"model": self.model, "messages": messages, "temperature": temperature}
        if seed is not None:
            body["seed"] = seed
        if max_tokens:
            body["max_tokens"] = max_tokens
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        t0 = time.perf_counter()
        r = _post(f"{self.base_url}/chat/completions", body, headers, self.timeout)
        ms = (time.perf_counter() - t0) * 1000
        u = r.get("usage") or {}
        return Completion(r["choices"][0]["message"]["content"] or "", r.get("model", self.model),
                          u.get("prompt_tokens", 0), u.get("completion_tokens", 0), ms)


def from_spec(spec: str, base_url: str | None = None):
    """'ollama:qwen3.5:4b', 'openai:gpt-x' (with base_url), 'sim:baseline'."""
    kind, _, model = spec.partition(":")
    if kind == "ollama":
        return Ollama(model, base_url or os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434"))
    if kind == "openai":
        if not base_url:
            raise ValueError("openai-compatible providers need --base-url")
        return OpenAICompatible(model, base_url, "ASSAY_API_KEY")
    if kind == "sim":
        from .simulate import PROFILES, Simulated
        if model not in PROFILES:
            raise ValueError(f"unknown simulated profile {model!r}; one of {sorted(PROFILES)}")
        return Simulated(PROFILES[model])
    raise ValueError(f"provider spec must start with ollama:, openai: or sim: (got {spec!r})")
