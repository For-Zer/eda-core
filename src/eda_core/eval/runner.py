"""Reproducible multi-model benchmark runner.

Given one set of test cases, a scoring function and several :class:`ModelConfig`
entries, the runner executes each case against each model and emits a report that can
be reproduced later:

* a machine-readable **JSON** report holding every per-case score, failure reason,
  token usage and latency, plus the model configuration fingerprints;
* a human-readable **Markdown** comparison table (provider, model, version, pass rate,
  core metrics, elapsed time, tokens).

Failure isolation is the point of a benchmark: one model timing out, refusing, or
returning unusable JSON must not abort the run — the case is recorded as a failure with
its error, and the rest of the matrix still executes.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .. import __version__ as EDA_CORE_VERSION
from .llm_client import LlmAdapter, LlmResponse, ModelConfig

__all__ = [
    "BenchmarkCase",
    "CaseResult",
    "ModelReport",
    "BenchmarkReport",
    "BenchmarkRunner",
    "ScoreResult",
]

Scorer = Callable[
    ["BenchmarkCase", "LlmResponse"], "ScoreResult | Mapping[str, Any] | float | bool"
]


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkCase:
    """One benchmark sample: the prompt, optional schema, and expected answer."""

    id: str
    user: str
    system: str = ""
    expected: Any = None
    response_schema: Mapping[str, Any] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not str(self.id or "").strip():
            raise ValueError("BenchmarkCase.id must not be empty")
        if self.weight <= 0:
            raise ValueError("BenchmarkCase.weight must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "system": self.system,
            "user": self.user,
            "expected": _jsonable(self.expected),
            "weight": self.weight,
            "metadata": _jsonable(dict(self.metadata)),
            "has_schema": self.response_schema is not None,
        }


def _jsonable(value: Any) -> Any:
    """Make a value JSON-safe, describing rich objects instead of failing the report.

    Case metadata routinely carries domain objects (a netlist, a geometry) that the
    scorer needs but a report cannot serialize.  Reports must never fail to write because
    a benchmark case holds live objects, so unknown types degrade to a short repr that
    still identifies the value in the JSON output.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    described = getattr(value, "summary", None)
    if callable(described):
        try:
            return {"__type__": type(value).__name__, "summary": str(described())}
        except Exception:  # noqa: BLE001 - a bad summary must not break the report
            pass
    return {"__type__": type(value).__name__, "repr": repr(value)[:200]}


@dataclass
class ScoreResult:
    """A scored case: pass/fail plus any numeric metrics the scorer reports."""

    passed: bool
    score: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)
    detail: str = ""

    @classmethod
    def coerce(cls, value: "ScoreResult | Mapping[str, Any] | float | bool") -> "ScoreResult":
        if isinstance(value, ScoreResult):
            return value
        if isinstance(value, bool):
            return cls(passed=value, score=1.0 if value else 0.0)
        if isinstance(value, (int, float)):
            return cls(passed=bool(value >= 0.5), score=float(value))
        if isinstance(value, Mapping):
            metrics = {
                str(k): float(v)
                for k, v in (value.get("metrics") or {}).items()
                if isinstance(v, (int, float))
            }
            score = value.get("score")
            if score is None:
                score = metrics.get("f1", metrics.get("score", 0.0))
            passed = value.get("passed")
            if passed is None:
                passed = float(score) >= 0.5
            return cls(
                passed=bool(passed),
                score=float(score),
                metrics=metrics,
                detail=str(value.get("detail") or ""),
            )
        raise TypeError(f"a scorer returned {type(value).__name__}, which cannot be interpreted")

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": round(self.score, 6),
            "metrics": {k: round(v, 6) for k, v in sorted(self.metrics.items())},
            "detail": self.detail,
        }


@dataclass
class CaseResult:
    """Outcome of running one case against one model."""

    case_id: str
    provider: str
    model: str
    passed: bool = False
    score: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)
    detail: str = ""
    error: str | None = None
    error_type: str | None = None
    text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    attempts: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "case_id": self.case_id,
            "provider": self.provider,
            "model": self.model,
            "passed": self.passed,
            "score": round(self.score, 6),
            "metrics": {k: round(v, 6) for k, v in sorted(self.metrics.items())},
            "detail": self.detail,
            "latency_s": round(self.latency_s, 4),
            "tokens": {
                "prompt": self.prompt_tokens,
                "completion": self.completion_tokens,
                "total": self.total_tokens,
            },
            "attempts": self.attempts,
        }
        if self.error is not None:
            payload["error"] = self.error
            payload["error_type"] = self.error_type
        return payload


@dataclass
class ModelReport:
    """Aggregated results for one model across all cases."""

    config: ModelConfig
    results: list[CaseResult] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def label(self) -> str:
        return self.config.label

    @property
    def case_count(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for result in self.results if result.passed and result.ok)

    @property
    def error_count(self) -> int:
        return sum(1 for result in self.results if not result.ok)

    @property
    def pass_rate(self) -> float:
        return self.passed_count / self.case_count if self.case_count else 0.0

    @property
    def mean_score(self) -> float:
        if not self.results:
            return 0.0
        return statistics.fmean(result.score for result in self.results)

    @property
    def mean_latency_s(self) -> float:
        completed = [result.latency_s for result in self.results if result.ok]
        return statistics.fmean(completed) if completed else 0.0

    @property
    def total_tokens(self) -> int:
        return sum(result.total_tokens for result in self.results)

    @property
    def metric_means(self) -> dict[str, float]:
        """Mean of every metric any scored case reported."""
        names = sorted({name for result in self.results for name in result.metrics})
        out: dict[str, float] = {}
        for name in names:
            values = [result.metrics[name] for result in self.results if name in result.metrics]
            if values:
                out[name] = statistics.fmean(values)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "config": self.config.fingerprint(),
            "case_count": self.case_count,
            "passed_count": self.passed_count,
            "pass_rate": round(self.pass_rate, 6),
            "mean_score": round(self.mean_score, 6),
            "error_count": self.error_count,
            "mean_latency_s": round(self.mean_latency_s, 4),
            "total_tokens": self.total_tokens,
            "metric_means": {k: round(v, 6) for k, v in self.metric_means.items()},
            "elapsed_s": round(self.elapsed_s, 4),
            "cases": [result.to_dict() for result in self.results],
        }


@dataclass
class BenchmarkReport:
    """The full benchmark: metadata plus one report per model."""

    suite: str
    models: list[ModelReport] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    cases: list[BenchmarkCase] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ranking(self) -> list[ModelReport]:
        """Models best-first by pass rate, then mean score, then latency."""
        return sorted(
            self.models,
            key=lambda report: (-report.pass_rate, -report.mean_score, report.mean_latency_s),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "created_at": self.created_at,
            "eda_core_version": EDA_CORE_VERSION,
            "metadata": dict(self.metadata),
            "cases": [case.to_dict() for case in self.cases],
            "models": [report.to_dict() for report in self.models],
        }

    # -- rendering -------------------------------------------------------
    def to_markdown(self) -> str:
        """Render the comparison table plus per-case detail."""
        metric_names = sorted({name for report in self.models for name in report.metric_means})
        header = [
            "Provider",
            "Model",
            "Version",
            "Pass rate",
            "Mean score",
            *metric_names,
            "Errors",
            "Mean latency (s)",
            "Tokens",
        ]
        rows: list[list[str]] = []
        for report in self.ranking:
            version = report.config.version or "-"
            rows.append(
                [
                    report.config.provider,
                    report.config.model,
                    version,
                    f"{report.passed_count}/{report.case_count} ({report.pass_rate:.1%})",
                    f"{report.mean_score:.4f}",
                    *(f"{report.metric_means.get(name, float('nan')):.4f}" for name in metric_names),
                    str(report.error_count),
                    f"{report.mean_latency_s:.2f}",
                    str(report.total_tokens),
                ]
            )

        lines = [
            f"# Benchmark report: {self.suite}",
            "",
            f"- Generated: {self.created_at}",
            f"- eda-core version: {EDA_CORE_VERSION}",
            f"- Cases: {len(self.cases)}",
            f"- Models: {len(self.models)}",
            "",
            "## Comparison",
            "",
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(":---" if i < 3 else "---:" for i in range(len(header))) + " |",
        ]
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")

        lines.extend(["", "## Ranking", ""])
        for index, report in enumerate(self.ranking, start=1):
            lines.append(
                f"{index}. **{report.config.provider} / {report.config.model}** — "
                f"pass rate {report.pass_rate:.1%}, mean score {report.mean_score:.4f}, "
                f"{report.error_count} error(s)"
            )

        lines.extend(["", "## Per-case results", ""])
        case_header = ["Case", *[report.config.label for report in self.models]]
        lines.append("| " + " | ".join(case_header) + " |")
        lines.append("| " + " | ".join([":---"] + ["---:"] * len(self.models)) + " |")
        for case in self.cases:
            cells = [case.id]
            for report in self.models:
                result = next((r for r in report.results if r.case_id == case.id), None)
                if result is None:
                    cells.append("—")
                elif not result.ok:
                    cells.append(f"ERROR ({result.error_type})")
                else:
                    cells.append(f"{'PASS' if result.passed else 'FAIL'} {result.score:.2f}")
            lines.append("| " + " | ".join(cells) + " |")

        errors = [
            (report.label, result)
            for report in self.models
            for result in report.results
            if not result.ok
        ]
        if errors:
            lines.extend(["", "## Errors", ""])
            for label, result in errors:
                lines.append(f"- `{label}` / `{result.case_id}`: {result.error_type}: {result.error}")

        lines.append("")
        return "\n".join(lines)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def write(self, directory: str | Path, *, stem: str | None = None) -> dict[str, Path]:
        """Write ``<stem>.json`` and ``<stem>.md`` into ``directory``."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        name = stem or _slug(self.suite)
        json_path = out / f"{name}.json"
        md_path = out / f"{name}.md"
        json_path.write_text(self.to_json(), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return {"json": json_path, "markdown": md_path}


def _slug(text: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "-" for char in text).strip("-")
    return cleaned or "benchmark"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class BenchmarkRunner:
    """Runs a case suite against multiple models and builds a :class:`BenchmarkReport`.

    ``adapter_factory`` receives a :class:`ModelConfig` and must return something with a
    ``complete(system, user, response_schema)`` method.  It is the seam tests use to
    substitute mock adapters, and the default builds a real :class:`LlmAdapter`.
    """

    def __init__(
        self,
        *,
        suite: str = "benchmark",
        adapter_factory: Callable[[ModelConfig], Any] | None = None,
        scorers: Mapping[str, Scorer] | None = None,
        default_scorer: Scorer | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.suite = suite
        self._adapter_factory = adapter_factory or (lambda config: LlmAdapter(config))
        self._scorers = dict(scorers or {})
        if default_scorer is None:
            default_scorer = _default_scorer
        self._default_scorer = default_scorer
        self.metadata = dict(metadata or {})

    def _scorer_for(self, case: BenchmarkCase) -> Scorer:
        """Pick the scorer by case metadata ``scorer``, then by suite default."""
        name = case.metadata.get("scorer") if isinstance(case.metadata, Mapping) else None
        if name and str(name) in self._scorers:
            return self._scorers[str(name)]
        return self._default_scorer

    def run(
        self,
        cases: Sequence[BenchmarkCase],
        configs: Sequence[ModelConfig] | Mapping[str, ModelConfig],
    ) -> BenchmarkReport:
        """Execute every case against every model (sequentially, deterministically)."""
        case_list = list(cases)
        if not case_list:
            raise ValueError("benchmark needs at least one case")
        config_list = list(configs.values()) if isinstance(configs, Mapping) else list(configs)
        if not config_list:
            raise ValueError("benchmark needs at least one model config")

        report = BenchmarkReport(
            suite=self.suite, cases=case_list, metadata=dict(self.metadata)
        )
        for config in config_list:
            report.models.append(self._run_model(config, case_list))
        return report

    def _run_model(
        self, config: ModelConfig, cases: Sequence[BenchmarkCase]
    ) -> ModelReport:
        model_report = ModelReport(config=config)
        started = time.perf_counter()
        try:
            adapter = self._adapter_factory(config)
        except Exception as exc:  # noqa: BLE001 - a broken config must not kill the run
            for case in cases:
                model_report.results.append(
                    CaseResult(
                        case_id=case.id,
                        provider=config.provider,
                        model=config.model,
                        error=str(exc),
                        error_type=type(exc).__name__,
                    )
                )
            model_report.elapsed_s = time.perf_counter() - started
            return model_report

        for case in cases:
            model_report.results.append(self._run_case(adapter, config, case))
        model_report.elapsed_s = time.perf_counter() - started
        return model_report

    def _run_case(self, adapter: Any, config: ModelConfig, case: BenchmarkCase) -> CaseResult:
        result = CaseResult(
            case_id=case.id, provider=config.provider, model=config.model
        )
        try:
            response = adapter.complete(
                case.system, case.user, case.response_schema
            )
        except Exception as exc:  # noqa: BLE001 - isolate the failure to this case
            result.error = str(exc)
            result.error_type = type(exc).__name__
            return result

        result.text = response.text
        result.prompt_tokens = response.prompt_tokens
        result.completion_tokens = response.completion_tokens
        result.total_tokens = response.total_tokens or (
            response.prompt_tokens + response.completion_tokens
        )
        result.latency_s = response.latency_s
        result.attempts = response.attempts

        try:
            scored = self._scorer_for(case)(case, response)
            score_result = ScoreResult.coerce(scored)
        except Exception as exc:  # noqa: BLE001 - a scorer bug is a case failure
            result.error = f"scorer failed: {exc}"
            result.error_type = type(exc).__name__
            return result

        result.passed = score_result.passed
        result.score = score_result.score
        result.metrics = dict(score_result.metrics)
        result.detail = score_result.detail
        return result


def _default_scorer(case: BenchmarkCase, response: LlmResponse) -> ScoreResult:
    """Default scoring: exact match on the parsed payload, else on the text.

    ``expected`` is compared case-insensitively when both sides are strings, which keeps
    short-answer suites usable without writing a scorer for each one.
    """
    if response.parsed is not None or case.expected is None:
        observed = response.parsed if response.parsed is not None else response.text
    else:
        observed = response.text
    expected = case.expected
    if expected is None:
        return ScoreResult(passed=bool(observed), score=1.0 if observed else 0.0)
    if isinstance(expected, str) and isinstance(observed, str):
        matched = expected.strip().casefold() == observed.strip().casefold()
    else:
        matched = expected == observed
    return ScoreResult(
        passed=matched,
        score=1.0 if matched else 0.0,
        detail="" if matched else f"expected {expected!r}, got {observed!r}",
    )