"""LLM client with pluggable back-ends and per-call logging.

Back-ends
  ollama  - local models through Ollama's /api/chat (num_ctx is set to the 3,000-token window,
            so the special challenge is enforced by the inference engine, not only by our code)
  openai  - any OpenAI-compatible endpoint (OpenAI, Groq, Together, vLLM, LM Studio ...)
  gemini  - Google Generative Language REST API
  mock    - deterministic rule-based stand-in used ONLY by unit tests / smoke tests

Every call is logged with: purpose, model, temperature, estimated and actual prompt tokens,
completion tokens, latency, and the (redacted) prompt and output.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass

import requests

from . import logger
from .config import CONFIG

try:                                    # optional, more exact token counts for budgeting
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:                       # pragma: no cover - offline machines
    _ENC = None


def count_tokens(text: str) -> int:
    """Token estimate used for budgeting BEFORE a call.

    With tiktoken available we use cl100k_base. Otherwise a calibrated heuristic: the
    larger of 1.33 tokens/word and 1 token/3.6 chars (+5% safety margin). The log stores
    estimate vs. the engine's real count so the estimation error can be reported.
    """
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    words = len(re.findall(r"\S+", text))
    return int(math.ceil(max(words * 1.33, len(text) / 3.6) * 1.05))


def count_messages(messages) -> int:
    return sum(count_tokens(m["content"]) + 4 for m in messages) + 2


class LLMError(Exception):
    pass


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    est_prompt_tokens: int
    model: str


class LLM:
    def __init__(self, backend: str | None = None, model: str | None = None):
        self.backend = backend or CONFIG.backend
        self.model = model or CONFIG.model
        if self.backend == "mock":
            from .mock_llm import MockLLM
            self._mock = MockLLM()

    # ------------------------------------------------------------------ public
    def chat(self, messages, *, purpose: str, temperature: float = 0.0, max_tokens: int | None = None,
             json_mode: bool = False) -> LLMResult:
        max_tokens = max_tokens or CONFIG.reply_reserve
        est = count_messages(messages)
        t0 = time.time()
        err = None
        for attempt in range(3):
            try:
                text, pt, ct = self._dispatch(messages, temperature, max_tokens, json_mode)
                break
            except Exception as e:      # network / server error -> short back-off then retry
                err = e
                time.sleep(0.5 * (attempt + 1))
        else:
            logger.log("llm_call", purpose=purpose, model=self.model, backend=self.backend, ok=False,
                       error=str(err)[:300], est_prompt_tokens=est, latency_ms=round((time.time() - t0) * 1000, 1))
            raise LLMError(str(err))
        latency = round((time.time() - t0) * 1000, 1)
        pt = pt if pt else est            # some servers do not report usage
        ct = ct if ct else count_tokens(text)
        logger.log("llm_call", purpose=purpose, model=self.model, backend=self.backend, ok=True,
                   temperature=temperature, max_tokens=max_tokens, json_mode=json_mode,
                   est_prompt_tokens=est, prompt_tokens=pt, completion_tokens=ct, latency_ms=latency,
                   prompt=[{"role": m["role"], "content": logger.redact(m["content"])} for m in messages],
                   output=logger.redact(text))
        return LLMResult(text, pt, ct, latency, est, self.model)

    # ------------------------------------------------------------------ back-ends
    def _dispatch(self, messages, temperature, max_tokens, json_mode):
        if self.backend == "mock":
            return self._mock.chat(messages, json_mode=json_mode)
        if self.backend == "ollama":
            return self._ollama(messages, temperature, max_tokens, json_mode)
        if self.backend == "openai":
            return self._openai(messages, temperature, max_tokens, json_mode)
        if self.backend == "gemini":
            return self._gemini(messages, temperature, max_tokens, json_mode)
        raise LLMError(f"unknown backend {self.backend}")

    def _ollama(self, messages, temperature, max_tokens, json_mode):
        body = {
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "seed": CONFIG.seed,
                        "num_ctx": CONFIG.context_window},
        }
        if json_mode:
            body["format"] = "json"
        r = requests.post(CONFIG.base_url.rstrip("/") + "/api/chat", json=body, timeout=CONFIG.request_timeout)
        r.raise_for_status()
        j = r.json()
        return j["message"]["content"], j.get("prompt_eval_count", 0), j.get("eval_count", 0)

    def _openai(self, messages, temperature, max_tokens, json_mode):
        body = {"model": self.model, "messages": messages, "temperature": temperature,
                "max_tokens": max_tokens, "seed": CONFIG.seed}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        url = CONFIG.base_url.rstrip("/")
        if not url.endswith("/v1"):
            url += "/v1"
        r = requests.post(url + "/chat/completions", json=body, timeout=CONFIG.request_timeout,
                          headers={"Authorization": f"Bearer {CONFIG.api_key}"})
        if r.status_code == 429:
            time.sleep(5)
        r.raise_for_status()
        j = r.json()
        u = j.get("usage", {})
        return j["choices"][0]["message"]["content"], u.get("prompt_tokens", 0), u.get("completion_tokens", 0)

    def _gemini(self, messages, temperature, max_tokens, json_mode):
        sys_txt = "\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages if m["role"] != "system"]
        body = {"contents": contents,
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}}
        if sys_txt:
            body["systemInstruction"] = {"parts": [{"text": sys_txt}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={CONFIG.api_key}"
        r = requests.post(url, json=body, timeout=CONFIG.request_timeout)
        if r.status_code == 429:
            time.sleep(8)
        r.raise_for_status()
        j = r.json()
        text = "".join(p.get("text", "") for p in j["candidates"][0]["content"]["parts"])
        u = j.get("usageMetadata", {})
        return text, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0)


def extract_json(text: str):
    """Pull the first JSON object out of a model reply (handles ```json fences / chatter)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            if t[i] == "{":
                depth += 1
            elif t[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except Exception:
                        break
        start = t.find("{", start + 1)
    raise ValueError("no JSON object found")
