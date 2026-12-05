"""Multi-provider LLM adapter over the OpenAI-compatible chat-completions API.

Every reasonably priced provider now exposes an OpenAI-compatible endpoint (DeepSeek,
Qwen/DashScope, Moonshot, Zhipu, together.ai, OpenRouter, vLLM, Ollama, plus OpenAI and
the Gemini and Claude compatibility gateways), so one client with a per-model config is
enough to benchmark them all:

    configs:
      - provider: deepseek
        model: deepseek-chat
        base_url: https://api.deepseek.com/v1
        api_key_env: DEEPSEEK_API_KEY
      - provider: qwen
        model: qwen-plus
        base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
        api_key_env: DASHSCOPE_API_KEY

API keys are **never** stored in a config file: a config may only name the environment
variable that holds the key, and that name is validated to be an env-var identifier so a
mistakenly pasted literal key is rejected loudly instead of silently shipped.

The adapter returns a structured :class:`LlmResponse` carrying the text, the optional
schema-validated payload, token usage and latency, which is exactly what the benchmark
runner needs to produce its comparison table.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import httpx
import yaml

__all__ = [
    "ModelConfig",
    "LlmResponse",
    "LlmAdapter",
    "LlmError",
    "LlmConfigurationError",
    "MissingApiKeyError",
    "LlmHttpError",
    "LlmResponseError",
    "SchemaValidationError",
    "load_model_configs",
    "load_model_configs_from_text",
    "parse_json_payload",
    "validate_against_schema",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class LlmError(RuntimeError):
    """Base class for adapter failures."""


class LlmConfigurationError(LlmError):
    """The model configuration itself is unusable (bad URL, hardcoded key, ...)."""


class MissingApiKeyError(LlmConfigurationError):
    """The environment variable named by ``api_key_env`` is not set."""


class LlmHttpError(LlmError):
    """The provider answered with a transport or HTTP-level failure."""

    def __init__(self, message: str, *, status_code: int | None = None, body: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class LlmResponseError(LlmError):
    """The provider answered but the payload had no usable content."""


class SchemaValidationError(LlmError):
    """The response could not be validated against ``response_schema``."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class ModelConfig:
    """One model endpoint.  ``api_key_env`` names the env var, never the key itself."""

    provider: str
    model: str
    base_url: str
    api_key_env: str
    version: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    timeout_s: float = 60.0
    max_retries: int = 2
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    extra_body: Mapping[str, Any] = field(default_factory=dict)
    supports_json_mode: bool = True

    def __post_init__(self) -> None:
        for name in ("provider", "model", "base_url", "api_key_env"):
            if not str(getattr(self, name) or "").strip():
                raise LlmConfigurationError(f"ModelConfig.{name} must not be empty")
        if not _ENV_NAME_RE.match(self.api_key_env):
            raise LlmConfigurationError(
                f"api_key_env {self.api_key_env!r} is not an environment variable name. "
                "Never put an API key in a config file: set the key in the environment and "
                "reference it as e.g. 'DEEPSEEK_API_KEY'."
            )
        if not self.base_url.startswith(("http://", "https://")):
            raise LlmConfigurationError(f"base_url must be http(s), got {self.base_url!r}")
        if self.temperature < 0:
            raise LlmConfigurationError("temperature must be >= 0")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise LlmConfigurationError("max_tokens must be positive when set")
        if self.timeout_s <= 0:
            raise LlmConfigurationError("timeout_s must be positive")
        if self.max_retries < 0:
            raise LlmConfigurationError("max_retries must be >= 0")

    @property
    def label(self) -> str:
        """Short human-readable identity used in reports."""
        return f"{self.provider}/{self.model}"

    @property
    def endpoint(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    def resolve_api_key(self) -> str:
        """Read the key from the environment; raise if the variable is unset."""
        value = os.environ.get(self.api_key_env, "").strip()
        if not value:
            raise MissingApiKeyError(
                f"environment variable {self.api_key_env!r} is not set (required for {self.label})"
            )
        return value

    def fingerprint(self) -> dict[str, Any]:
        """Configuration identity recorded in reports (never includes the key)."""
        return {
            "provider": self.provider,
            "model": self.model,
            "version": self.version,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ModelConfig":
        """Build a config from a parsed mapping, rejecting literal keys."""
        if "api_key" in data or "key" in data or "token" in data:
            raise LlmConfigurationError(
                "config declares a literal 'api_key'/'key'/'token'; API keys must come from "
                "the environment via 'api_key_env'"
            )
        known = {
            "provider",
            "model",
            "base_url",
            "api_key_env",
            "version",
            "temperature",
            "max_tokens",
            "timeout_s",
            "max_retries",
            "extra_headers",
            "extra_body",
            "supports_json_mode",
        }
        unknown = set(data) - known
        if unknown:
            raise LlmConfigurationError(f"unknown ModelConfig field(s): {sorted(unknown)}")
        try:
            return cls(
                provider=str(data["provider"]),
                model=str(data["model"]),
                base_url=str(data["base_url"]),
                api_key_env=str(data["api_key_env"]),
                version=data.get("version"),
                temperature=float(data.get("temperature", 0.0)),
                max_tokens=data.get("max_tokens"),
                timeout_s=float(data.get("timeout_s", 60.0)),
                max_retries=int(data.get("max_retries", 2)),
                extra_headers=dict(data.get("extra_headers") or {}),
                extra_body=dict(data.get("extra_body") or {}),
                supports_json_mode=bool(data.get("supports_json_mode", True)),
            )
        except KeyError as exc:
            raise LlmConfigurationError(f"missing required ModelConfig field: {exc}") from exc


def load_model_configs_from_text(
    text: str, *, fmt: str | None = None
) -> dict[str, ModelConfig]:
    """Parse a JSON or YAML model-config document into ``{key: ModelConfig}``.

    Accepted shapes::

        {"models": [ {...}, {...} ]}          # list under "models"
        {"models": {"deepseek": {...}}}      # mapping under "models"
        [ {...}, {...} ]                     # bare list
        {"deepseek": {...}, "qwen": {...}}   # bare mapping

    Keys default to ``provider/model`` so two vendors can share a model name.
    """
    raw = text.strip()
    if not raw:
        raise LlmConfigurationError("model config document is empty")
    detected = (fmt or "").lower()
    if not detected:
        detected = "json" if raw[:1] in "{[" else "yaml"
    try:
        if detected == "json":
            data = json.loads(raw)
        else:
            data = yaml.safe_load(raw)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise LlmConfigurationError(f"model config is not valid {detected}: {exc}") from exc
    if data is None:
        raise LlmConfigurationError("model config document is empty")

    if isinstance(data, Mapping) and "models" in data:
        entries = data["models"]
    else:
        entries = data

    configs: dict[str, ModelConfig] = {}
    if isinstance(entries, Mapping):
        for key, value in entries.items():
            if not isinstance(value, Mapping):
                raise LlmConfigurationError(f"config entry {key!r} must be a mapping")
            config = ModelConfig.from_mapping(value)
            configs[str(key)] = config
    elif isinstance(entries, Sequence) and not isinstance(entries, (str, bytes)):
        for index, value in enumerate(entries):
            if not isinstance(value, Mapping):
                raise LlmConfigurationError(f"config entry #{index} must be a mapping")
            config = ModelConfig.from_mapping(value)
            configs[config.label] = config
    else:
        raise LlmConfigurationError(
            f"model config must be a list or mapping, got {type(entries).__name__}"
        )
    if not configs:
        raise LlmConfigurationError("model config defines no models")
    return configs


def load_model_configs(path: str | Path) -> dict[str, ModelConfig]:
    """Load model configurations from a JSON or YAML file."""
    file_path = Path(path)
    if not file_path.exists():
        raise LlmConfigurationError(f"model config file not found: {file_path}")
    fmt = "json" if file_path.suffix.lower() == ".json" else "yaml"
    return load_model_configs_from_text(
        file_path.read_text(encoding="utf-8"), fmt=fmt
    )


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


@dataclass
class LlmResponse:
    """One model completion, with usage and the schema-validated payload."""

    text: str
    provider: str = ""
    model: str = ""
    version: str | None = None
    parsed: Any = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    attempts: int = 1
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "version": self.version,
            "text": self.text,
            "parsed": self.parsed,
            "usage": self.usage,
            "latency_s": round(self.latency_s, 4),
            "attempts": self.attempts,
        }


# ---------------------------------------------------------------------------
# Schema validation / JSON extraction
# ---------------------------------------------------------------------------

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def parse_json_payload(text: str) -> Any:
    """Extract a JSON value from model output, tolerating fences and surrounding prose."""
    if text is None:
        raise SchemaValidationError("model returned no text to parse as JSON")
    candidates: list[str] = [text.strip()]
    candidates.extend(match.group(1).strip() for match in _JSON_FENCE_RE.finditer(text))
    stripped = text.strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        start = stripped.find(opener)
        end = stripped.rfind(closer)
        if 0 <= start < end:
            candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise SchemaValidationError(f"model output contains no valid JSON: {text[:200]!r}")


_TYPE_ALIASES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
    "null": (type(None),),
}


def validate_against_schema(payload: Any, schema: Mapping[str, Any], *, path: str = "$") -> None:
    """Validate ``payload`` against the JSON-schema subset the harness uses.

    Supports ``type``, ``required``, ``properties``, ``items``, ``enum`` and
    ``additionalProperties: false`` — enough to check structured model answers without
    pulling in a schema engine.  Raises :class:`SchemaValidationError` on mismatch.
    """
    if not isinstance(schema, Mapping):
        raise SchemaValidationError(f"{path}: schema must be an object")

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        allowed = _TYPE_ALIASES.get(expected_type)
        if allowed is None:
            raise SchemaValidationError(f"{path}: unsupported schema type {expected_type!r}")
        # bool is a subclass of int in Python; keep JSON semantics.
        if expected_type in {"integer", "number"} and isinstance(payload, bool):
            raise SchemaValidationError(f"{path}: expected {expected_type}, got boolean")
        if not isinstance(payload, allowed):
            raise SchemaValidationError(
                f"{path}: expected {expected_type}, got {type(payload).__name__}"
            )
    elif isinstance(expected_type, (list, tuple)):
        candidates = [t for t in expected_type if t != "null"]
        if payload is not None and not any(
            isinstance(payload, _TYPE_ALIASES.get(t, ())) for t in candidates
        ):
            raise SchemaValidationError(
                f"{path}: expected one of {list(expected_type)}, got {type(payload).__name__}"
            )

    if "const" in schema and payload != schema["const"]:
        raise SchemaValidationError(f"{path}: expected constant {schema['const']!r}")
    if "enum" in schema and payload not in schema["enum"]:
        raise SchemaValidationError(f"{path}: {payload!r} is not one of {schema['enum']}")

    if isinstance(payload, Mapping):
        properties = schema.get("properties") or {}
        for name in schema.get("required") or []:
            if name not in payload:
                raise SchemaValidationError(f"{path}: missing required property {name!r}")
        if schema.get("additionalProperties") is False:
            unknown = set(payload) - set(properties)
            if unknown:
                raise SchemaValidationError(f"{path}: unexpected propert(ies) {sorted(unknown)}")
        for name, subschema in properties.items():
            if name in payload:
                validate_against_schema(payload[name], subschema, path=f"{path}.{name}")

    if isinstance(payload, list):
        items = schema.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(payload):
                validate_against_schema(item, items, path=f"{path}[{index}]")


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


@runtime_checkable
class SupportsComplete(Protocol):
    """Anything the benchmark runner can call: the adapter, or a test double."""

    def complete(
        self,
        system: str,
        user: str,
        response_schema: Mapping[str, Any] | None = None,
    ) -> LlmResponse: ...


def _build_messages(system: str, user: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system and system.strip():
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    return messages


def _json_instruction(schema: Mapping[str, Any]) -> str:
    return (
        "Reply with a single JSON value that validates against this JSON Schema, "
        "and nothing else (no prose, no markdown fence):\n"
        + json.dumps(schema, ensure_ascii=False, sort_keys=True)
    )


class LlmAdapter:
    """Adapter for one :class:`ModelConfig` over an OpenAI-compatible endpoint."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        transport: httpx.BaseTransport | None = None,
        api_key: str | None = None,
    ) -> None:
        self.config = config
        self._api_key = api_key
        self._transport = transport
        self._client = client
        self._async_client = async_client

    # -- key handling ----------------------------------------------------
    @property
    def api_key(self) -> str:
        if self._api_key:
            return self._api_key
        return self.config.resolve_api_key()

    # -- request building ------------------------------------------------
    def build_payload(
        self,
        system: str,
        user: str,
        response_schema: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the chat-completions request body for one call."""
        messages = _build_messages(system, user)
        if response_schema is not None:
            instruction = _json_instruction(response_schema)
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"] = f"{messages[-1]['content']}\n\n{instruction}"
            else:
                messages.append({"role": "user", "content": instruction})
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "stream": False,
        }
        if self.config.max_tokens is not None:
            payload["max_tokens"] = self.config.max_tokens
        if response_schema is not None and self.config.supports_json_mode:
            payload["response_format"] = {"type": "json_object"}
        payload.update(dict(self.config.extra_body))
        return payload

    def build_headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(dict(self.config.extra_headers))
        return headers

    # -- response handling -----------------------------------------------
    def _parse_response(
        self, data: Mapping[str, Any], response_schema: Mapping[str, Any] | None, started: float
    ) -> LlmResponse:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LlmResponseError(f"response has no choices: {str(data)[:300]}")
        first = choices[0] if isinstance(choices[0], Mapping) else {}
        message = first.get("message") if isinstance(first.get("message"), Mapping) else {}
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise LlmResponseError("response content is empty")
        usage_raw = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
        prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
        completion_tokens = int(usage_raw.get("completion_tokens") or 0)
        total_tokens = int(usage_raw.get("total_tokens") or prompt_tokens + completion_tokens)

        parsed = None
        if response_schema is not None:
            parsed = parse_json_payload(text)
            validate_against_schema(parsed, response_schema)

        return LlmResponse(
            text=text,
            provider=self.config.provider,
            model=str(data.get("model") or self.config.model),
            version=self.config.version,
            parsed=parsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_s=time.perf_counter() - started,
            raw=dict(data),
        )

    def _handle_response(
        self, response: httpx.Response, response_schema: Mapping[str, Any] | None, started: float
    ) -> LlmResponse:
        if response.status_code >= 400:
            raise LlmHttpError(
                f"HTTP {response.status_code} from {self.config.endpoint}: {response.text[:300]}",
                status_code=response.status_code,
                body=response.text,
            )
        try:
            data = response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise LlmHttpError(
                f"response is not JSON: {response.text[:300]}", status_code=response.status_code
            ) from exc
        if not isinstance(data, Mapping):
            raise LlmHttpError("response JSON root is not an object")
        return self._parse_response(data, response_schema, started)

    @staticmethod
    def _is_retryable(exc: LlmHttpError) -> bool:
        return exc.status_code in {408, 409, 425, 429, 500, 502, 503, 504}

    # -- sync ------------------------------------------------------------
    def complete(
        self,
        system: str,
        user: str,
        response_schema: Mapping[str, Any] | None = None,
    ) -> LlmResponse:
        """Call the endpoint synchronously, retrying transient failures."""
        payload = self.build_payload(system, user, response_schema)
        headers = self.build_headers()
        attempts = self.config.max_retries + 1
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            started = time.perf_counter()
            try:
                if self._client is not None:
                    response = self._client.post(
                        self.config.endpoint, json=payload, headers=headers
                    )
                else:
                    with httpx.Client(
                        timeout=self.config.timeout_s, transport=self._transport
                    ) as client:
                        response = client.post(
                            self.config.endpoint, json=payload, headers=headers
                        )
            except httpx.HTTPError as exc:
                last_error = LlmHttpError(f"transport error: {exc}")
                if attempt < attempts:
                    time.sleep(0.5 * attempt)
                    continue
                raise last_error from exc
            try:
                result = self._handle_response(response, response_schema, started)
            except LlmHttpError as exc:
                last_error = exc
                if attempt < attempts and self._is_retryable(exc):
                    time.sleep(0.5 * attempt)
                    continue
                raise
            result.attempts = attempt
            return result
        raise last_error or LlmError("request failed without an error")

    async def acomplete(
        self,
        system: str,
        user: str,
        response_schema: Mapping[str, Any] | None = None,
    ) -> LlmResponse:
        """Call the endpoint asynchronously, retrying transient failures."""
        payload = self.build_payload(system, user, response_schema)
        headers = self.build_headers()
        attempts = self.config.max_retries + 1
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            started = time.perf_counter()
            try:
                if self._async_client is not None:
                    response = await self._async_client.post(
                        self.config.endpoint, json=payload, headers=headers
                    )
                else:
                    async with httpx.AsyncClient(
                        timeout=self.config.timeout_s, transport=self._transport
                    ) as client:
                        response = await client.post(
                            self.config.endpoint, json=payload, headers=headers
                        )
            except httpx.HTTPError as exc:
                last_error = LlmHttpError(f"transport error: {exc}")
                if attempt < attempts:
                    await asyncio.sleep(0.5 * attempt)
                    continue
                raise last_error from exc
            try:
                result = self._handle_response(response, response_schema, started)
            except LlmHttpError as exc:
                last_error = exc
                if attempt < attempts and self._is_retryable(exc):
                    await asyncio.sleep(0.5 * attempt)
                    continue
                raise
            result.attempts = attempt
            return result
        raise last_error or LlmError("request failed without an error")