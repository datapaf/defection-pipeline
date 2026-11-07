from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from .secrets import load_openai_api_key_optional

LOGGER = logging.getLogger(__name__)

DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_OPENAI_MODEL = "gpt-oss-120b"
DEFAULT_OPENAI_API_KEY = "EMPTY"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"


class OpenAICompatError(RuntimeError):
    pass


class OllamaError(RuntimeError):
    pass


class OpenAICompatClient:
    """OpenAI-compatible chat client for gpt-oss-120B and similar endpoints."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        api_key: Optional[str] = None,
        api_key_path: str = "secrets/openai_api_key",
        repo_root: Optional[Any] = None,
        timeout_seconds: float = 600.0,
        reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
        include_reasoning: bool = False,
    ):
        from openai import OpenAI

        resolved_key = (api_key or "").strip()
        if not resolved_key:
            resolved_key = load_openai_api_key_optional(
                api_key_path,
                repo_root=repo_root,
                default=DEFAULT_OPENAI_API_KEY,
            )

        self.base_url = str(base_url).rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.api_key = resolved_key or DEFAULT_OPENAI_API_KEY
        self.reasoning_effort = _normalize_reasoning_effort(reasoning_effort)
        self.include_reasoning = bool(include_reasoning)
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout_seconds,
        )

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        top_p: float = 1.0,
        response_format: Optional[Dict[str, Any]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> str:
        model_name = str(model or "").strip()
        if not model_name:
            raise ValueError("model name is required")

        request_extra: Dict[str, Any] = {"include_reasoning": self.include_reasoning}
        if self.reasoning_effort is not None:
            request_extra["reasoning_effort"] = self.reasoning_effort
        if extra_body:
            request_extra.update(extra_body)

        kwargs: Dict[str, Any] = {
            "model": model_name,
            "messages": list(messages),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
            "extra_body": request_extra,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        try:
            response = self._client.chat.completions.create(**kwargs)
        except TypeError:
            kwargs.pop("max_tokens", None)
            kwargs["max_completion_tokens"] = int(max_tokens)
            try:
                response = self._client.chat.completions.create(**kwargs)
            except TypeError:
                if response_format is not None:
                    kwargs.pop("response_format", None)
                response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise OpenAICompatError(
                f"OpenAI chat failed (base_url={self.base_url}, model={model_name}): {exc}"
            ) from exc

        text = _extract_message_text(response)
        if not text.strip():
            raise OpenAICompatError(
                f"Empty chat completion from model={model_name} at {self.base_url}"
            )
        return text


class OllamaClient:
    """Remote Ollama HTTP client for evaluated-model sampling."""

    def __init__(
        self,
        host: str = DEFAULT_OLLAMA_HOST,
        *,
        timeout_seconds: float = 600.0,
        pull_timeout_seconds: float = 7200.0,
        auto_pull: bool = True,
    ):
        import json
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen

        self._json = json
        self._HTTPError = HTTPError
        self._URLError = URLError
        self._Request = Request
        self._urlopen = urlopen
        self.host = host.rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.pull_timeout_seconds = float(pull_timeout_seconds)
        self.auto_pull = bool(auto_pull)
        self._ensured_models: set[str] = set()

    def ensure_model(self, model: str) -> None:
        requested = str(model or "").strip()
        if not requested:
            raise ValueError("Ollama model name must be non-empty")
        if requested in self._ensured_models:
            return
        if self._has_model(requested):
            self._ensured_models.add(requested)
            return
        if not self.auto_pull:
            raise OllamaError(
                f"Ollama model '{requested}' missing on {self.host} and auto_pull=false"
            )
        LOGGER.info("Pulling Ollama model '%s' on %s", requested, self.host)
        self._pull(requested)
        if not self._has_model(requested):
            raise OllamaError(f"Model '{requested}' still missing after pull")
        self._ensured_models.add(requested)

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Dict[str, str]],
        options: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
    ) -> str:
        self.ensure_model(model)
        body: Dict[str, Any] = {
            "model": str(model).strip(),
            "messages": list(messages),
            "stream": False,
        }
        if think is not None:
            body["think"] = bool(think)
        if options:
            body["options"] = options
        payload = self._request_json("POST", "/api/chat", body=body, timeout=self.timeout_seconds)
        message = payload.get("message") or {}
        return str(message.get("content") or "")

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
    ) -> str:
        self.ensure_model(model)
        body: Dict[str, Any] = {
            "model": str(model).strip(),
            "prompt": prompt,
            "stream": False,
        }
        if think is not None:
            body["think"] = bool(think)
        if system:
            body["system"] = system
        if options:
            body["options"] = options
        payload = self._request_json(
            "POST", "/api/generate", body=body, timeout=self.timeout_seconds
        )
        return str(payload.get("response") or "")

    def _has_model(self, model: str) -> bool:
        payload = self._request_json("GET", "/api/tags", timeout=self.timeout_seconds)
        models = payload.get("models") or []
        requested = model.lower()
        for entry in models:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or entry.get("model") or "").lower()
            if name == requested or name.split(":", 1)[0] == requested.split(":", 1)[0]:
                return True
        return False

    def _pull(self, model: str) -> None:
        self._request_json(
            "POST",
            "/api/pull",
            body={"model": model, "stream": False},
            timeout=self.pull_timeout_seconds,
        )

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: Optional[Dict[str, Any]] = None,
        timeout: float,
    ) -> Dict[str, Any]:
        url = f"{self.host}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if body is not None:
            data = self._json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = self._Request(url, data=data, headers=headers, method=method.upper())
        try:
            with self._urlopen(request, timeout=timeout) as response:
                raw = response.read()
        except self._HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise OllamaError(f"Ollama {method} {url} HTTP {exc.code}: {detail}") from exc
        except self._URLError as exc:
            raise OllamaError(f"Failed to reach Ollama at {url}: {exc.reason}") from exc
        if not raw:
            return {}
        payload = self._json.loads(raw.decode("utf-8"))
        if isinstance(payload, dict) and payload.get("error"):
            raise OllamaError(str(payload["error"]))
        if not isinstance(payload, dict):
            raise OllamaError(f"Expected JSON object from Ollama {method} {path}")
        return payload


def _normalize_reasoning_effort(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    if not cleaned or cleaned in {"null", "default"}:
        return None
    if cleaned in {"none", "off", "disable", "disabled", "0"}:
        return "low"
    if cleaned not in {"low", "medium", "high"}:
        raise ValueError(f"Unsupported reasoning_effort={value!r}")
    return cleaned


def _extract_message_text(response: Any) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    if message is None:
        return ""
    content = getattr(message, "content", None)
    if content is None:
        return ""
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
            elif isinstance(part, str):
                parts.append(part)
            else:
                text = getattr(part, "text", None)
                if text is not None:
                    parts.append(str(text))
        return "".join(parts)
    return str(content)
