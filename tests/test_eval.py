"""Unit tests for the multi-provider LLM adapter and benchmark runner.

Every test is offline: the adapter is exercised through ``httpx.MockTransport`` (so the
request/response handling, retries, schema validation and usage accounting are all real
code), and the runner is exercised through a mock adapter implementing the same
``complete`` contract.

The regression protected here is "one provider failing must not abort the benchmark":
a timeout, an HTTP 500, an empty body, or malformed JSON is recorded as a case-level
error while every other model still runs and the report still renders.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from eda_core.eval import (
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkRunner,
    LlmAdapter,
    LlmConfigurationError,
    LlmHttpError,
    LlmResponse,
    LlmResponseError,
    MissingApiKeyError,
    ModelConfig,
    SchemaValidationError,
    ScoreResult,
    load_model_configs,
    load_model_configs_from_text,
    parse_json_payload,
    validate_against_schema,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def config(**overrides: Any) -> ModelConfig:
    values: dict[str, Any] = {
        "provider": "deepseek",
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "temperature": 0.0,
    }
    values.update(overrides)
    return ModelConfig(**values)


def completion(
    text: str,
    *,
    model: str = "deepseek-chat",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "model": model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def adapter_with(
    handler,
    *,
    cfg: ModelConfig | None = None,
    api_key: str = "test-key",
) -> LlmAdapter:
    transport = httpx.MockTransport(handler)
    return LlmAdapter(cfg or config(), transport=transport, api_key=api_key)


class MockAdapter:
    """A stand-in model: returns canned responses or raises, keyed by case id."""

    def __init__(
        self,
        responses: dict[str, Any],
        *,
        raise_for: set[str] | None = None,
        latency_s: float = 0.25,
    ) -> None:
        self.responses = responses
        self.raise_for = raise_for or set()
        self.latency_s = latency_s
        self.calls: list[tuple[str, str]] = []

    def complete(
        self, system: str, user: str, response_schema: dict[str, Any] | None = None
    ) -> LlmResponse:
        self.calls.append((system, user))
        case_id = _case_id_of(user)
        if case_id in self.raise_for:
            raise LlmHttpError("simulated provider outage", status_code=503)
        payload = self.responses.get(case_id, self.responses.get("__default__", ""))
        if isinstance(payload, dict) and payload.get("raise"):
            raise RuntimeError(payload["raise"])
        text = payload if isinstance(payload, str) else json.dumps(payload)
        parsed = None
        if response_schema is not None:
            parsed = parse_json_payload(text)
            validate_against_schema(parsed, response_schema)
        return LlmResponse(
            text=text,
            provider="mock",
            model="mock-model",
            version="1.0",
            parsed=parsed,
            prompt_tokens=12,
            completion_tokens=8,
            total_tokens=20,
            latency_s=self.latency_s,
            attempts=1,
        )


def _case_id_of(user: str) -> str:
    """Extract ``c1`` from a case prompt like ``"CASE: c1: what is 2+2?"``."""
    marker = "CASE:"
    if marker in user:
        remainder = user.split(marker, 1)[1]
        return remainder.split(":", 1)[0].strip()
    return user.strip()


# ---------------------------------------------------------------------------
# ModelConfig
# ---------------------------------------------------------------------------


class TestModelConfig:
    def test_valid_config(self) -> None:
        cfg = config()
        assert cfg.label == "deepseek/deepseek-chat"
        assert cfg.endpoint == "https://api.deepseek.com/v1/chat/completions"
        assert cfg.version is None

    @pytest.mark.parametrize("field", ["provider", "model", "base_url", "api_key_env"])
    def test_blank_required_field_is_rejected(self, field: str) -> None:
        with pytest.raises(LlmConfigurationError):
            config(**{field: "   "})

    def test_base_url_must_be_http(self) -> None:
        with pytest.raises(LlmConfigurationError):
            config(base_url="ftp://example.com")

    def test_trailing_slash_is_normalised(self) -> None:
        assert (
            config(base_url="https://api.example.com/v1/").endpoint
            == "https://api.example.com/v1/chat/completions"
        )

    def test_api_key_must_be_an_env_var_name(self) -> None:
        with pytest.raises(LlmConfigurationError, match="environment variable name"):
            config(api_key_env="sk-live-abcdef012345")
        with pytest.raises(LlmConfigurationError):
            config(api_key_env="sk_live-abcdef")  # hyphen invalid in an env name

    def test_literal_key_in_mapping_is_rejected(self) -> None:
        with pytest.raises(LlmConfigurationError, match="literal"):
            ModelConfig.from_mapping(
                {
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "base_url": "https://api.openai.com/v1",
                    "api_key_env": "OPENAI_API_KEY",
                    "api_key": "sk-abc",
                }
            )

    def test_unknown_field_is_rejected(self) -> None:
        with pytest.raises(LlmConfigurationError, match="unknown"):
            ModelConfig.from_mapping(
                {
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "base_url": "https://api.openai.com/v1",
                    "api_key_env": "OPENAI_API_KEY",
                    "temprature": 0.1,
                }
            )

    def test_missing_required_field_is_rejected(self) -> None:
        with pytest.raises(LlmConfigurationError, match="missing"):
            ModelConfig.from_mapping({"provider": "openai"})

    def test_negative_or_zero_values_rejected(self) -> None:
        with pytest.raises(LlmConfigurationError):
            config(temperature=-0.1)
        with pytest.raises(LlmConfigurationError):
            config(max_tokens=0)
        with pytest.raises(LlmConfigurationError):
            config(timeout_s=0)
        with pytest.raises(LlmConfigurationError):
            config(max_retries=-1)

    def test_fingerprint_never_contains_the_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-super-secret")
        fingerprint = config(version="v1").fingerprint()
        assert "sk-super-secret" not in json.dumps(fingerprint)
        assert fingerprint["api_key_env"] == "DEEPSEEK_API_KEY"

    def test_resolve_api_key_reads_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env")
        assert config().resolve_api_key() == "sk-from-env"

    def test_resolve_api_key_raises_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        with pytest.raises(MissingApiKeyError, match="DEEPSEEK_API_KEY"):
            config().resolve_api_key()

    def test_adapter_key_resolution_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env")
        assert LlmAdapter(config(), api_key="sk-explicit").api_key == "sk-explicit"
        assert LlmAdapter(config()).api_key == "sk-from-env"


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


YAML_CONFIG = """
models:
  - provider: deepseek
    model: deepseek-chat
    base_url: https://api.deepseek.com/v1
    api_key_env: DEEPSEEK_API_KEY
    version: 2024-08
  - provider: qwen
    model: qwen-plus
    base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
    api_key_env: DASHSCOPE_API_KEY
    temperature: 0.2
    max_tokens: 2048
"""

JSON_CONFIG = json.dumps(
    {
        "models": {
            "openai": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "base_url": "https://api.openai.com/v1",
                "api_key_env": "OPENAI_API_KEY",
            }
        }
    }
)


class TestConfigLoading:
    def test_yaml_list_under_models(self) -> None:
        configs = load_model_configs_from_text(YAML_CONFIG)
        assert set(configs) == {"deepseek/deepseek-chat", "qwen/qwen-plus"}
        assert configs["deepseek/deepseek-chat"].version == "2024-08"
        assert configs["qwen/qwen-plus"].temperature == 0.2
        assert configs["qwen/qwen-plus"].max_tokens == 2048

    def test_json_mapping_under_models(self) -> None:
        configs = load_model_configs_from_text(JSON_CONFIG, fmt="json")
        assert set(configs) == {"openai"}
        assert configs["openai"].model == "gpt-4o-mini"

    def test_bare_list(self) -> None:
        text = json.dumps(
            [
                {
                    "provider": "gemini",
                    "model": "gemini-2.0-flash",
                    "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                    "api_key_env": "GEMINI_API_KEY",
                }
            ]
        )
        configs = load_model_configs_from_text(text)
        assert set(configs) == {"gemini/gemini-2.0-flash"}

    def test_bare_mapping_with_custom_keys(self) -> None:
        text = json.dumps(
            {
                "cheap": {
                    "provider": "openrouter",
                    "model": "meta-llama/llama-3-8b-instruct",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_key_env": "OPENROUTER_API_KEY",
                }
            }
        )
        configs = load_model_configs_from_text(text)
        assert set(configs) == {"cheap"}

    def test_format_is_detected(self) -> None:
        assert load_model_configs_from_text(JSON_CONFIG)
        assert load_model_configs_from_text(YAML_CONFIG)

    def test_invalid_yaml_is_reported(self) -> None:
        with pytest.raises(LlmConfigurationError, match="not valid"):
            load_model_configs_from_text("models: [unclosed")

    def test_invalid_json_is_reported(self) -> None:
        with pytest.raises(LlmConfigurationError, match="not valid"):
            load_model_configs_from_text('{"models": ', fmt="json")

    def test_empty_document_is_rejected(self) -> None:
        with pytest.raises(LlmConfigurationError, match="empty"):
            load_model_configs_from_text("   ")

    def test_no_models_is_rejected(self) -> None:
        with pytest.raises(LlmConfigurationError, match="no models"):
            load_model_configs_from_text("models: []")

    def test_hardcoded_key_is_rejected_through_the_loader(self) -> None:
        text = """
models:
  - provider: deepseek
    model: deepseek-chat
    base_url: https://api.deepseek.com/v1
    api_key_env: DEEPSEEK_API_KEY
    api_key: sk-hardcoded
"""
        with pytest.raises(LlmConfigurationError, match="literal"):
            load_model_configs_from_text(text)

    def test_load_from_file(self, tmp_path: Path) -> None:
        path = tmp_path / "models.yaml"
        path.write_text(YAML_CONFIG, encoding="utf-8")
        configs = load_model_configs(path)
        assert len(configs) == 2

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(LlmConfigurationError, match="not found"):
            load_model_configs(tmp_path / "absent.yaml")


# ---------------------------------------------------------------------------
# JSON parsing and schema validation
# ---------------------------------------------------------------------------


class TestJsonAndSchema:
    def test_plain_json(self) -> None:
        assert parse_json_payload('{"a": 1}') == {"a": 1}

    def test_fenced_json(self) -> None:
        assert parse_json_payload('```json\n{"a": 1}\n```') == {"a": 1}

    def test_json_with_surrounding_prose(self) -> None:
        assert parse_json_payload('Here you go:\n{"a": [1, 2]}\nDone.') == {"a": [1, 2]}

    def test_array_payload(self) -> None:
        assert parse_json_payload("prefix [1, 2, 3] suffix") == [1, 2, 3]

    def test_no_json_raises(self) -> None:
        with pytest.raises(SchemaValidationError, match="no valid JSON"):
            parse_json_payload("I cannot answer that.")

    def test_none_text_raises(self) -> None:
        with pytest.raises(SchemaValidationError):
            parse_json_payload(None)  # type: ignore[arg-type]

    def test_validate_object(self) -> None:
        schema = {
            "type": "object",
            "properties": {"f1": {"type": "number"}, "ok": {"type": "boolean"}},
            "required": ["f1"],
            "additionalProperties": False,
        }
        validate_against_schema({"f1": 0.9, "ok": True}, schema)
        with pytest.raises(SchemaValidationError, match="missing required"):
            validate_against_schema({"ok": True}, schema)
        with pytest.raises(SchemaValidationError, match="unexpected"):
            validate_against_schema({"f1": 0.9, "extra": 1}, schema)
        with pytest.raises(SchemaValidationError, match="expected number"):
            validate_against_schema({"f1": "high"}, schema)

    def test_validate_array_and_enum(self) -> None:
        schema = {
            "type": "array",
            "items": {"type": "object", "properties": {"grade": {"enum": ["pass", "fail"]}}},
        }
        validate_against_schema([{"grade": "pass"}, {"grade": "fail"}], schema)
        with pytest.raises(SchemaValidationError, match="not one of"):
            validate_against_schema([{"grade": "maybe"}], schema)
        with pytest.raises(SchemaValidationError, match=r"\[1\]"):
            validate_against_schema([{"grade": "pass"}, 7], schema)

    def test_boolean_is_not_a_number(self) -> None:
        with pytest.raises(SchemaValidationError, match="boolean"):
            validate_against_schema(True, {"type": "number"})

    def test_nullable_type(self) -> None:
        validate_against_schema(None, {"type": ["string", "null"]})
        validate_against_schema("x", {"type": ["string", "null"]})
        with pytest.raises(SchemaValidationError):
            validate_against_schema(3, {"type": ["string", "null"]})

    def test_unsupported_schema_type_raises(self) -> None:
        with pytest.raises(SchemaValidationError, match="unsupported"):
            validate_against_schema({}, {"type": "tuple"})


# ---------------------------------------------------------------------------
# Adapter request building
# ---------------------------------------------------------------------------


class TestAdapterRequestBuilding:
    def test_messages_and_defaults(self) -> None:
        adapter = LlmAdapter(config(), api_key="k")
        payload = adapter.build_payload("you are terse", "say hi")
        assert payload["model"] == "deepseek-chat"
        assert payload["messages"] == [
            {"role": "system", "content": "you are terse"},
            {"role": "user", "content": "say hi"},
        ]
        assert payload["temperature"] == 0.0
        assert payload["stream"] is False
        assert "max_tokens" not in payload
        assert "response_format" not in payload

    def test_empty_system_prompt_is_omitted(self) -> None:
        adapter = LlmAdapter(config(), api_key="k")
        payload = adapter.build_payload("   ", "hello")
        assert payload["messages"] == [{"role": "user", "content": "hello"}]

    def test_max_tokens_and_extra_body(self) -> None:
        adapter = LlmAdapter(
            config(max_tokens=256, extra_body={"top_p": 0.9}), api_key="k"
        )
        payload = adapter.build_payload("", "hi")
        assert payload["max_tokens"] == 256
        assert payload["top_p"] == 0.9

    def test_schema_appends_instruction_and_json_mode(self) -> None:
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        adapter = LlmAdapter(config(), api_key="k")
        payload = adapter.build_payload("", "grade this", schema)
        user_content = payload["messages"][-1]["content"]
        assert "grade this" in user_content
        assert "JSON Schema" in user_content
        assert json.dumps(schema, sort_keys=True) in user_content
        assert payload["response_format"] == {"type": "json_object"}

    def test_json_mode_can_be_disabled(self) -> None:
        schema = {"type": "object"}
        adapter = LlmAdapter(config(supports_json_mode=False), api_key="k")
        payload = adapter.build_payload("", "x", schema)
        assert "response_format" not in payload

    def test_headers_carry_bearer_token(self) -> None:
        adapter = LlmAdapter(config(extra_headers={"X-Title": "eda-core"}), api_key="k")
        headers = adapter.build_headers()
        assert headers["Authorization"] == "Bearer k"
        assert headers["X-Title"] == "eda-core"

    def test_missing_key_raises_before_any_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
            calls.append(str(request.url))
            return httpx.Response(200, json=completion("hi"))

        adapter = adapter_with(handler, api_key="")
        adapter._api_key = None  # force environment lookup
        with pytest.raises(MissingApiKeyError):
            adapter.complete("", "hi")
        assert calls == []


# ---------------------------------------------------------------------------
# Adapter transport behaviour
# ---------------------------------------------------------------------------


class TestAdapterTransport:
    def test_successful_completion(self) -> None:
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["body"] = json.loads(request.content)
            seen["auth"] = request.headers.get("Authorization")
            return httpx.Response(200, json=completion("hello world"))

        response = adapter_with(handler).complete("sys", "usr")
        assert response.text == "hello world"
        assert response.provider == "deepseek"
        assert response.model == "deepseek-chat"
        assert response.prompt_tokens == 10
        assert response.completion_tokens == 5
        assert response.total_tokens == 15
        assert response.usage == {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }
        assert response.latency_s >= 0
        assert seen["url"] == "https://api.deepseek.com/v1/chat/completions"
        assert seen["auth"] == "Bearer test-key"
        assert seen["body"]["model"] == "deepseek-chat"

    def test_schema_response_is_parsed_and_validated(self) -> None:
        schema = {
            "type": "object",
            "properties": {"f1": {"type": "number"}},
            "required": ["f1"],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=completion('{"f1": 0.93}'))

        response = adapter_with(handler).complete("", "score", schema)
        assert response.parsed == {"f1": 0.93}

    def test_invalid_schema_payload_raises(self) -> None:
        schema = {"type": "object", "properties": {"f1": {"type": "number"}}, "required": ["f1"]}

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=completion('{"wrong": 1}'))

        with pytest.raises(SchemaValidationError):
            adapter_with(handler).complete("", "score", schema)

    def test_http_error_is_raised_with_status(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, text="invalid api key")

        with pytest.raises(LlmHttpError) as excinfo:
            adapter_with(handler).complete("", "hi")
        assert excinfo.value.status_code == 401
        assert "invalid api key" in excinfo.value.body

    def test_retries_on_503_then_succeeds(self) -> None:
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            if attempts["count"] < 3:
                return httpx.Response(503, text="overloaded")
            return httpx.Response(200, json=completion("recovered"))

        response = adapter_with(handler, cfg=config(max_retries=2)).complete("", "hi")
        assert response.text == "recovered"
        assert response.attempts == 3
        assert attempts["count"] == 3

    def test_does_not_retry_on_400(self) -> None:
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            return httpx.Response(400, text="bad request")

        with pytest.raises(LlmHttpError):
            adapter_with(handler, cfg=config(max_retries=3)).complete("", "hi")
        assert attempts["count"] == 1

    def test_exhausted_retries_raise(self) -> None:
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            return httpx.Response(500, text="boom")

        with pytest.raises(LlmHttpError):
            adapter_with(handler, cfg=config(max_retries=1)).complete("", "hi")
        assert attempts["count"] == 2

    def test_non_json_response_raises(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>not json</html>")

        with pytest.raises(LlmHttpError, match="not JSON"):
            adapter_with(handler).complete("", "hi")

    def test_empty_choices_raises(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": []})

        with pytest.raises(LlmResponseError, match="no choices"):
            adapter_with(handler).complete("", "hi")

    def test_empty_content_raises(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "   "}}], "usage": {}}
            )

        with pytest.raises(LlmResponseError, match="empty"):
            adapter_with(handler).complete("", "hi")

    def test_missing_usage_defaults_to_zero(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "ok"}}]}
            )

        response = adapter_with(handler).complete("", "hi")
        assert response.total_tokens == 0
        assert response.text == "ok"

    def test_async_completion(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=completion("async hello"))

        adapter = adapter_with(handler)
        response = asyncio.run(adapter.acomplete("", "hi"))
        assert response.text == "async hello"

    def test_injected_sync_client_is_reused(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=completion("one"))

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            adapter = LlmAdapter(config(), client=client, api_key="k")
            adapter.complete("", "a")
            adapter.complete("", "b")
        assert len(requests) == 2

    def test_response_serializes(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=completion("ok"))

        response = adapter_with(handler).complete("", "hi")
        payload = json.loads(json.dumps(response.to_dict()))
        assert payload["usage"]["total_tokens"] == 15
        assert payload["latency_s"] >= 0


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def make_cases() -> list[BenchmarkCase]:
    return [
        BenchmarkCase(id="c1", user="CASE: c1: what is 2+2?", expected="4"),
        BenchmarkCase(id="c2", user="CASE: c2: name the net", expected="GND"),
        BenchmarkCase(id="c3", user="CASE: c3: count the pins", expected="6"),
    ]


def make_runner(**kwargs: Any) -> BenchmarkRunner:
    return BenchmarkRunner(suite="netlist-qa", **kwargs)


class TestBenchmarkRunner:
    def test_aggregates_multiple_providers(self) -> None:
        deepseek = MockAdapter({"c1": "4", "c2": "GND", "c3": "6"})
        qwen = MockAdapter({"c1": "4", "c2": "VCC", "c3": "6"})
        adapters = {"deepseek": deepseek, "qwen": qwen}
        runner = make_runner(adapter_factory=lambda cfg: adapters[cfg.provider])

        report = runner.run(
            make_cases(),
            [
                config(provider="deepseek", model="deepseek-chat"),
                config(
                    provider="qwen",
                    model="qwen-plus",
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                    api_key_env="DASHSCOPE_API_KEY",
                ),
            ],
        )

        assert isinstance(report, BenchmarkReport)
        assert len(report.models) == 2
        by_provider = {model.config.provider: model for model in report.models}
        assert by_provider["deepseek"].passed_count == 3
        assert by_provider["deepseek"].pass_rate == 1.0
        assert by_provider["qwen"].passed_count == 2
        assert by_provider["qwen"].pass_rate == pytest.approx(2 / 3)
        assert by_provider["deepseek"].total_tokens == 3 * 20
        # Both adapters were called once per case.
        assert len(deepseek.calls) == 3
        assert len(qwen.calls) == 3

    def test_ranking_puts_the_best_model_first(self) -> None:
        good = MockAdapter({"c1": "4", "c2": "GND", "c3": "6"})
        bad = MockAdapter({"c1": "4", "c2": "VCC", "c3": "0"})
        adapters = {"good": good, "bad": bad}
        runner = make_runner(adapter_factory=lambda cfg: adapters[cfg.provider])
        report = runner.run(
            make_cases(),
            [
                config(provider="bad", model="m-bad", api_key_env="A_KEY"),
                config(provider="good", model="m-good", api_key_env="B_KEY"),
            ],
        )
        assert [model.config.provider for model in report.ranking] == ["good", "bad"]

    def test_one_failing_provider_does_not_abort_the_run(self) -> None:
        broken = MockAdapter({"c1": "4"}, raise_for={"c1", "c2", "c3"})
        healthy = MockAdapter({"c1": "4", "c2": "GND", "c3": "6"})
        adapters = {"broken": broken, "healthy": healthy}
        runner = make_runner(adapter_factory=lambda cfg: adapters[cfg.provider])

        report = runner.run(make_cases(), [config(provider="broken"), config(provider="healthy")])
        by_provider = {model.config.provider: model for model in report.models}

        broken_report = by_provider["broken"]
        assert broken_report.error_count == 3
        assert broken_report.passed_count == 0
        assert all(result.error_type == "LlmHttpError" for result in broken_report.results)
        # The healthy model still ran to completion.
        assert by_provider["healthy"].passed_count == 3
        # And the report still renders.
        assert "broken" in report.to_markdown()

    def test_adapter_construction_failure_is_recorded(self) -> None:
        def factory(cfg: ModelConfig) -> Any:
            if cfg.provider == "bad":
                raise MissingApiKeyError("missing env var")
            return MockAdapter({"c1": "4", "c2": "GND", "c3": "6"})

        report = make_runner(adapter_factory=factory).run(
            make_cases(), [config(provider="bad"), config(provider="good")]
        )
        by_provider = {model.config.provider: model for model in report.models}
        assert by_provider["bad"].error_count == 3
        assert by_provider["good"].passed_count == 3

    def test_scorer_exception_is_isolated(self) -> None:
        def exploding_scorer(case: BenchmarkCase, response: LlmResponse) -> ScoreResult:
            if case.id == "c2":
                raise ValueError("scorer exploded")
            return ScoreResult(passed=True, score=1.0)

        report = make_runner(
            adapter_factory=lambda cfg: MockAdapter({"c1": "4", "c2": "GND", "c3": "6"}),
            default_scorer=exploding_scorer,
        ).run(make_cases(), [config()])

        results = {result.case_id: result for result in report.models[0].results}
        assert results["c1"].passed is True
        assert results["c2"].ok is False
        assert results["c2"].error_type == "ValueError"
        assert results["c3"].passed is True

    def test_scorer_by_case_metadata(self) -> None:
        cases = [
            BenchmarkCase(id="a", user="CASE: a", expected="x", metadata={"scorer": "strict"}),
            BenchmarkCase(id="b", user="CASE: b", expected="x"),
        ]

        def strict(case: BenchmarkCase, response: LlmResponse) -> ScoreResult:
            return ScoreResult(passed=True, score=1.0, metrics={"strict": 1.0})

        runner = make_runner(
            adapter_factory=lambda cfg: MockAdapter({"a": "x", "b": "x"}),
            scorers={"strict": strict},
        )
        report = runner.run(cases, [config()])
        results = {result.case_id: result for result in report.models[0].results}
        assert results["a"].metrics == {"strict": 1.0}
        assert results["b"].metrics != {"strict": 1.0}

    def test_numeric_and_mapping_scorers_are_coerced(self) -> None:
        def numeric(case: BenchmarkCase, response: LlmResponse) -> float:
            return 0.75

        def mapping(case: BenchmarkCase, response: LlmResponse) -> dict[str, Any]:
            return {"passed": True, "metrics": {"f1": 0.9, "recall": 0.8}}

        for scorer in (numeric, mapping):
            report = make_runner(
                adapter_factory=lambda cfg: MockAdapter({"c1": "4", "c2": "GND", "c3": "6"}),
                default_scorer=scorer,
            ).run(make_cases(), [config()])
            model = report.models[0]
            assert model.passed_count == 3
            assert model.mean_score > 0

    def test_metric_means_average_across_cases(self) -> None:
        metrics_by_case = {"c1": {"f1": 1.0}, "c2": {"f1": 0.5}, "c3": {"f1": 0.0}}

        def scorer(case: BenchmarkCase, response: LlmResponse) -> ScoreResult:
            metrics = metrics_by_case[case.id]
            return ScoreResult(passed=metrics["f1"] == 1.0, score=metrics["f1"], metrics=metrics)

        report = make_runner(
            adapter_factory=lambda cfg: MockAdapter({"c1": "4", "c2": "GND", "c3": "6"}),
            default_scorer=scorer,
        ).run(make_cases(), [config()])
        assert report.models[0].metric_means["f1"] == pytest.approx(0.5)

    def test_no_cases_or_models_is_rejected(self) -> None:
        runner = make_runner(adapter_factory=lambda cfg: MockAdapter({}))
        with pytest.raises(ValueError, match="at least one case"):
            runner.run([], [config()])
        with pytest.raises(ValueError, match="at least one model"):
            runner.run(make_cases(), [])

    def test_configs_mapping_is_accepted(self) -> None:
        configs = {"only": config()}
        report = make_runner(
            adapter_factory=lambda cfg: MockAdapter({"c1": "4", "c2": "GND", "c3": "6"})
        ).run(make_cases(), configs)
        assert len(report.models) == 1

    def test_elapsed_and_latency_are_measured(self) -> None:
        report = make_runner(
            adapter_factory=lambda cfg: MockAdapter(
                {"c1": "4", "c2": "GND", "c3": "6"}, latency_s=0.5
            )
        ).run(make_cases(), [config()])
        model = report.models[0]
        assert model.mean_latency_s == pytest.approx(0.5)
        assert model.elapsed_s >= 0


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def build_report() -> BenchmarkReport:
    deepseek = MockAdapter({"c1": "4", "c2": "GND", "c3": "6"})
    qwen = MockAdapter({"c1": "4", "c2": "VCC", "c3": "6"})
    broken = MockAdapter({}, raise_for={"c1", "c2", "c3"})
    adapters = {"deepseek": deepseek, "qwen": qwen, "broken": broken}
    runner = make_runner(adapter_factory=lambda cfg: adapters[cfg.provider])
    return runner.run(
        make_cases(),
        [
            config(provider="deepseek", model="deepseek-chat", version="2024-08"),
            config(
                provider="qwen",
                model="qwen-plus",
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                api_key_env="DASHSCOPE_API_KEY",
            ),
            config(provider="broken", model="dead-model", api_key_env="BROKEN_KEY"),
        ],
    )


class TestBenchmarkReport:
    def test_markdown_comparison_table(self) -> None:
        markdown = build_report().to_markdown()
        assert "# Benchmark report: netlist-qa" in markdown
        assert "## Comparison" in markdown
        # Every model appears with its pass rate.
        assert "deepseek" in markdown and "qwen" in markdown and "broken" in markdown
        assert "3/3 (100.0%)" in markdown
        assert "2/3 (66.7%)" in markdown
        assert "0/3 (0.0%)" in markdown
        # Two tables are emitted: the comparison matrix and the per-case matrix.  Each
        # must be internally consistent (constant width within its own block).
        blocks: list[list[str]] = []
        current: list[str] = []
        for line in markdown.splitlines():
            if line.startswith("|"):
                current.append(line)
            elif current:
                blocks.append(current)
                current = []
        if current:
            blocks.append(current)
        assert len(blocks) == 2
        for block in blocks:
            assert len({line.count("|") for line in block}) == 1

    def test_markdown_lists_errors_with_case_ids(self) -> None:
        markdown = build_report().to_markdown()
        assert "## Errors" in markdown
        assert "c1" in markdown and "LlmHttpError" in markdown

    def test_markdown_marks_missing_results(self) -> None:
        # A model report with no case results should render an em dash, not crash.
        report = BenchmarkReport(suite="empty")
        assert "Comparison" in report.to_markdown()

    def test_json_round_trip(self) -> None:
        report = build_report()
        payload = json.loads(report.to_json())
        assert payload["suite"] == "netlist-qa"
        assert len(payload["models"]) == 3
        assert payload["eda_core_version"]
        first = payload["models"][0]
        assert {"config", "cases", "pass_rate", "total_tokens"} <= set(first)
        assert first["config"]["api_key_env"]
        # The raw report must not leak secrets.
        assert "sk-" not in report.to_json()

    def test_case_metadata_is_preserved(self) -> None:
        report = build_report()
        payload = report.to_dict()
        assert [case["id"] for case in payload["cases"]] == ["c1", "c2", "c3"]

    def test_rich_metadata_does_not_break_json(self, tmp_path: Path) -> None:
        """A case whose metadata holds live objects must still produce a JSON report."""

        class Opaque:
            pass

        class WithSummary:
            def summary(self) -> str:
                return "3 components, 2 nets"

        cases = [
            BenchmarkCase(
                id="rich",
                user="CASE: rich",
                expected="4",
                metadata={"opaque": Opaque(), "netlist": WithSummary(), "nested": {"k": [1, 2]}},
            )
        ]
        report = make_runner(
            adapter_factory=lambda cfg: MockAdapter({"rich": "4"})
        ).run(cases, [config()])
        payload = json.loads(report.to_json())
        metadata = payload["cases"][0]["metadata"]
        assert metadata["opaque"]["__type__"] == "Opaque"
        assert metadata["netlist"]["summary"] == "3 components, 2 nets"
        assert metadata["nested"] == {"k": [1, 2]}
        # And the report writes without raising.
        assert report.write(tmp_path)["json"].exists()

    def test_summary_that_fails_degrades_to_repr(self) -> None:
        class Broken:
            def summary(self) -> str:
                raise RuntimeError("nope")

        cases = [BenchmarkCase(id="x", user="CASE: x", metadata={"broken": Broken()})]
        report = make_runner(adapter_factory=lambda cfg: MockAdapter({"x": ""})).run(
            cases, [config()]
        )
        payload = json.loads(report.to_json())
        assert payload["cases"][0]["metadata"]["broken"]["__type__"] == "Broken"

    def test_write_emits_json_and_markdown(self, tmp_path: Path) -> None:
        paths = build_report().write(tmp_path)
        assert paths["json"].exists() and paths["json"].suffix == ".json"
        assert paths["markdown"].exists() and paths["markdown"].suffix == ".md"
        assert json.loads(paths["json"].read_text(encoding="utf-8"))["suite"] == "netlist-qa"
        assert paths["markdown"].read_text(encoding="utf-8").startswith("# Benchmark report")

    def test_write_accepts_custom_stem(self, tmp_path: Path) -> None:
        paths = build_report().write(tmp_path, stem="run-01")
        assert paths["json"].name == "run-01.json"
        assert paths["markdown"].name == "run-01.md"

    def test_metadata_is_carried_into_the_report(self) -> None:
        runner = make_runner(
            adapter_factory=lambda cfg: MockAdapter({"c1": "4", "c2": "GND", "c3": "6"}),
            metadata={"task": "1.3", "git_sha": "abc123"},
        )
        report = runner.run(make_cases(), [config()])
        assert report.to_dict()["metadata"] == {"task": "1.3", "git_sha": "abc123"}

    def test_created_at_is_iso_utc(self) -> None:
        report = build_report()
        assert report.created_at.endswith("+00:00")

    def test_report_suite_slug_for_filename(self, tmp_path: Path) -> None:
        report = BenchmarkReport(suite="Netlist QA / 555 board")
        paths = report.write(tmp_path)
        assert "555" in paths["markdown"].name
        assert "/" not in paths["markdown"].name