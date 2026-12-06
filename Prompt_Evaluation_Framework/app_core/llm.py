"""LLM integration: Groq (OpenAI-compatible REST API) and a built-in Mock Mode.

The Groq API key is only ever read from the ``GROQ_API_KEY`` environment
variable (optionally populated from a local ``.env`` file). It is never stored
in code, logs or reports.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, List, Optional

from utils.helpers import SAMPLE_DATASET_PATH, content_terms, sentences

try:  # optional convenience: load variables from .env
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - python-dotenv is optional at runtime
    pass

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Groq retires models regularly; this default can be changed with GROQ_MODEL
# or in the dashboard. Check https://console.groq.com/docs/models.
DEFAULT_MODEL = "openai/gpt-oss-120b"
SUGGESTED_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b"]
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Generic LLM failure (network, API, malformed response)."""


class AuthenticationError(LLMError):
    """Missing or rejected API key (not retryable)."""


class RateLimitError(LLMError):
    """Rate limit still exceeded after all retries."""


@dataclass
class LLMConfig:
    model: str = ""
    temperature: float = 0.2
    max_tokens: int = 700
    mock_mode: Optional[bool] = None  # None -> automatic (mock when no key)
    timeout: float = 60.0
    max_retries: int = 3

    def __post_init__(self) -> None:
        if not self.model:
            self.model = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if self.max_tokens < 16:
            raise ValueError("max_tokens must be at least 16")


@dataclass
class LLMResponse:
    text: str
    elapsed: float
    model: str
    mock: bool
    error: str = ""
    retries: int = 0
    auth_error: bool = False  # missing / rejected API key: retrying cannot help

    @property
    def ok(self) -> bool:
        return not self.error


def get_api_key() -> str:
    return os.getenv("GROQ_API_KEY", "").strip()


def api_key_configured() -> bool:
    key = get_api_key()
    return bool(key) and not key.lower().startswith("your_")


# ---------------------------------------------------------------------------
# Mock engine
# ---------------------------------------------------------------------------
class MockEngine:
    """Deterministic offline text generator used when no API key is available.

    It imitates how different prompt styles shape an answer (concise,
    step-by-step, structured, ...) so the whole pipeline can be demonstrated.
    Responses are SIMULATED - they are not produced by a language model.
    """

    def __init__(self) -> None:
        self._kb: List[tuple] = []
        try:
            import pandas as pd

            df = pd.read_csv(SAMPLE_DATASET_PATH)
            for q, a in zip(df["question"], df["reference_answer"]):
                self._kb.append((set(content_terms(str(q))), str(a)))
        except Exception:
            self._kb = []

    def _lookup(self, question: str) -> Optional[str]:
        terms = set(content_terms(question))
        best, best_score = None, 0.0
        for kb_terms, answer in self._kb:
            if not kb_terms or not terms:
                continue
            score = len(terms & kb_terms) / len(kb_terms | terms)
            if score > best_score:
                best, best_score = answer, score
        return best if best_score >= 0.5 else None

    @staticmethod
    def _extract_question(prompt: str) -> str:
        match = re.search(r"Question:\s*(.+?)(?:\n\s*\n|\nRespond|\Z)", prompt, re.S)
        if match:
            return match.group(1).strip()
        lines = [ln for ln in prompt.splitlines() if ln.strip()]
        # plain prompts are only the question; guided prompts end with it
        return lines[0] if len(lines) == 1 else next((ln for ln in lines if ln.strip().endswith("?")), lines[-1] if lines else prompt)

    def generate(self, system_prompt: str, prompt: str) -> str:
        question = self._extract_question(prompt)
        knowledge = self._lookup(question)
        style = (system_prompt + " " + prompt).lower()
        sents = sentences(knowledge) if knowledge else []
        rng = random.Random(int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16))

        if not sents:
            topic = " ".join(content_terms(question)[:6]) or "the topic"
            sents = [
                f"This is a simulated mock-mode answer about {topic}.",
                "Mock mode does not use a language model and cannot supply real facts.",
                "Add a Groq API key to evaluate real model output.",
            ]

        if "exactly this format" in style or "summary:" in style:
            return (
                f"Summary: {sents[0]}\n"
                f"Details: {' '.join(sents[1:3]) or sents[0]}\n"
                "Example: A simple everyday case illustrates the same idea."
            )
        if "numbered" in style or "step by step" in style or "step-by-step" in style:
            steps = [f"{i}. {s}" for i, s in enumerate(sents, 1)]
            steps.append(f"{len(steps) + 1}. In summary, these steps address: {question}")
            return "Here is a step-by-step explanation:\n" + "\n".join(steps)
        if "one or two sentences" in style or "briefly" in style:
            return sents[0]
        if "subject-matter expert" in style or "thorough" in style or "expert" in style:
            extra = rng.choice([
                "This is generally accepted, although details can vary by context.",
                "Experts note that the idea is often simplified in introductory material.",
            ])
            return " ".join(sents) + " " + extra
        # baseline: a plain, somewhat partial answer (first sentence plus a clipped second one)
        if len(sents) == 1:
            return sents[0]
        second = sents[1].split()
        clipped = " ".join(second[: max(4, int(len(second) * 0.6))]).rstrip(",;") + "."
        return sents[0] + " " + clipped

    @staticmethod
    def simulated_latency(prompt: str, text: str) -> float:
        seed = int(hashlib.sha256((prompt + text).encode()).hexdigest()[:8], 16)
        return round(0.15 + 0.004 * len(text.split()) + (seed % 100) / 1000.0, 3)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class LLMClient:
    """Generates responses via Groq, or via the mock engine."""

    def __init__(self, config: Optional[LLMConfig] = None, sleep: Callable[[float], None] = time.sleep):
        self.config = config or LLMConfig()
        self._sleep = sleep
        self._mock = MockEngine()

    @property
    def mock_mode(self) -> bool:
        if self.config.mock_mode is None:
            return not api_key_configured()
        return bool(self.config.mock_mode)

    def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        """Never raises: failures are returned in ``LLMResponse.error``."""
        if self.mock_mode:
            start = time.perf_counter()
            text = self._mock.generate(system_prompt, prompt)
            measured = time.perf_counter() - start
            return LLMResponse(text, measured + self._mock.simulated_latency(prompt, text), self.config.model, True)
        start = time.perf_counter()
        try:
            text, retries = self._call_groq(prompt, system_prompt)
            return LLMResponse(text, time.perf_counter() - start, self.config.model, False, retries=retries)
        except AuthenticationError as exc:
            return LLMResponse("", time.perf_counter() - start, self.config.model, False, error=str(exc), auth_error=True)
        except LLMError as exc:
            return LLMResponse("", time.perf_counter() - start, self.config.model, False, error=str(exc))

    # -- Groq ----------------------------------------------------------
    def _request(self, path: str, payload: Optional[dict] = None) -> dict:
        key = get_api_key()
        if not key:
            raise AuthenticationError("GROQ_API_KEY is not set. Add it to .env or enable Mock Mode.")
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{GROQ_BASE_URL}{path}",
            data=data,
            method="POST" if payload is not None else "GET",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "prompt-evaluation-framework/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _call_groq(self, prompt: str, system_prompt: str) -> tuple:
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_completion_tokens": self.config.max_tokens,
        }
        last_error = "unknown error"
        for attempt in range(self.config.max_retries + 1):
            try:
                body = self._request("/chat/completions", payload)
                content = (body.get("choices") or [{}])[0].get("message", {}).get("content")
                if not content or not str(content).strip():
                    raise LLMError("The model returned an empty response.")
                return str(content).strip(), attempt
            except urllib.error.HTTPError as exc:
                detail = self._error_detail(exc)
                if exc.code in (401, 403):
                    raise AuthenticationError(f"Groq rejected the API key (HTTP {exc.code}). {detail}") from exc
                last_error = f"HTTP {exc.code}: {detail}"
                if exc.code not in RETRYABLE_STATUS:
                    raise LLMError(f"Groq API error - {last_error}") from exc
                if attempt < self.config.max_retries:
                    self._sleep(self._backoff(attempt, exc.headers.get("retry-after")))
                    continue
                if exc.code == 429:
                    raise RateLimitError(f"Rate limit exceeded after {attempt + 1} attempts. {detail}") from exc
                raise LLMError(f"Groq API error after {attempt + 1} attempts - {last_error}") from exc
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
                last_error = f"network error: {getattr(exc, 'reason', exc)}"
                if attempt < self.config.max_retries:
                    self._sleep(self._backoff(attempt, None))
                    continue
                raise LLMError(f"Could not reach Groq after {attempt + 1} attempts - {last_error}") from exc
            except json.JSONDecodeError as exc:
                raise LLMError("Groq returned a response that is not valid JSON.") from exc
        raise LLMError(last_error)  # pragma: no cover

    @staticmethod
    def _backoff(attempt: int, retry_after: Optional[str]) -> float:
        if retry_after:
            try:
                return min(float(retry_after), 30.0)
            except ValueError:
                pass
        return min(2.0 ** attempt, 20.0)

    @staticmethod
    def _error_detail(exc: urllib.error.HTTPError) -> str:
        try:
            body = json.loads(exc.read().decode("utf-8"))
            return str(body.get("error", {}).get("message", ""))[:300]
        except Exception:
            return ""

    def list_models(self) -> List[str]:
        """Live model list from Groq; falls back to suggestions on any problem."""
        if self.mock_mode:
            return list(SUGGESTED_MODELS)
        try:
            body = self._request("/models")
            ids = sorted(m["id"] for m in body.get("data", []) if "id" in m)
            skip = ("whisper", "tts", "guard", "orpheus", "playai", "compound")
            ids = [i for i in ids if not any(s in i.lower() for s in skip)]
            return ids or list(SUGGESTED_MODELS)
        except Exception:
            return list(SUGGESTED_MODELS)
