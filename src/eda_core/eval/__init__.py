"""Multi-model adapter layer and benchmark evaluation runner."""

from .llm_client import (
    LlmAdapter,
    LlmConfigurationError,
    LlmError,
    LlmHttpError,
    LlmResponse,
    LlmResponseError,
    MissingApiKeyError,
    ModelConfig,
    SchemaValidationError,
    load_model_configs,
    load_model_configs_from_text,
    parse_json_payload,
    validate_against_schema,
)
from .runner import (
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkRunner,
    CaseResult,
    ModelReport,
    ScoreResult,
)

__all__ = [
    "BenchmarkCase",
    "BenchmarkReport",
    "BenchmarkRunner",
    "CaseResult",
    "LlmAdapter",
    "LlmConfigurationError",
    "LlmError",
    "LlmHttpError",
    "LlmResponse",
    "LlmResponseError",
    "MissingApiKeyError",
    "ModelConfig",
    "ModelReport",
    "SchemaValidationError",
    "ScoreResult",
    "load_model_configs",
    "load_model_configs_from_text",
    "parse_json_payload",
    "validate_against_schema",
]