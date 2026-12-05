"""Offline benchmark demo for the eval layer (Task 1.3).

Two things are demonstrated, both fully offline and reproducible:

1. **A real suite with the real scorer.**  The cases are netlist-repair tasks whose
   answers are graded by ``eda_core.netlist.compare_pin_net_pairs`` — the same
   connectivity F1 the rest of the toolkit uses.  A *scripted* adapter plays the part of
   three models (a perfect one, a partial one, a broken one) so the runner is exercised
   end to end without spending money or requiring API keys.  This is a harness smoke
   test, not a model quality claim.

2. **Real-provider configurations.**  ``--print-config`` writes a ready-to-fill config
   for DeepSeek/Qwen/Gemini/OpenAI-style endpoints that names only env vars, which is the
   shape a paid run would use.

Usage:
    python scripts/verify_eval_demo.py [--out <dir>]
    python scripts/verify_eval_demo.py --print-config
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eda_core.eval import (  # noqa: E402
    BenchmarkCase,
    BenchmarkRunner,
    LlmHttpError,
    LlmResponse,
    ModelConfig,
    ScoreResult,
    load_model_configs_from_text,
)
from eda_core.netlist import (  # noqa: E402
    NetlistGraph,
    PinRef,
    compare_pin_net_pairs,
    parse_jlceda_netlist,
)

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
OUT = Path(__file__).resolve().parents[1] / "output" / "eval_demo"

MODEL_CONFIGS_YAML = """\
# Fill in the environment variables, then run a real benchmark:
#   export DEEPSEEK_API_KEY=... DASHSCOPE_API_KEY=... OPENAI_API_KEY=...
# No key ever belongs in this file.
models:
  - provider: deepseek
    model: deepseek-chat
    base_url: https://api.deepseek.com/v1
    api_key_env: DEEPSEEK_API_KEY
  - provider: qwen
    model: qwen-plus
    base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
    api_key_env: DASHSCOPE_API_KEY
  - provider: openai
    model: gpt-4o-mini
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
"""


# ---------------------------------------------------------------------------
# The repair task: given a broken netlist, name the net that lost a pin
# ---------------------------------------------------------------------------


def real_netlist() -> NetlistGraph:
    """The 555 project netlist captured from JLCEDA Pro 4.1.126."""
    return parse_jlceda_netlist((DATA / "netlist_555_page0.json").read_text(encoding="utf-8"))


def broken_netlist(designator: str, pin: str) -> tuple[NetlistGraph, str]:
    """Detach one pin and report which net it used to belong to."""
    graph = real_netlist()
    original_net = graph.net_of(PinRef(designator, pin)) or ""
    components = dict(graph.components)
    pin_to_net = {
        key: value for key, value in graph.pin_to_net.items() if key != PinRef(designator, pin)
    }
    return (
        NetlistGraph.build(components, pin_to_net, metadata={"broken_pin": f"{designator}.{pin}"}),
        original_net,
    )


def netlist_scorer(case: BenchmarkCase, response: LlmResponse) -> ScoreResult:
    """Grade a proposed repair with the shared connectivity F1 comparator.

    The model is asked for the net name; any name that makes the netlist electrically
    equivalent to the truth scores 1.0, which is exactly the "equivalent fix counts"
    rule the toolkit promises.
    """
    broken: NetlistGraph = case.metadata["broken"]
    truth: NetlistGraph = case.metadata["truth"]
    proposed = (response.parsed or {}).get("net") if isinstance(response.parsed, dict) else None
    if not isinstance(proposed, str) or not proposed.strip():
        return ScoreResult(passed=False, score=0.0, detail="no net name returned")

    repaired = NetlistGraph.build(
        broken.components,
        {**broken.pin_to_net, case.metadata["pin_ref"]: proposed.strip().upper()},
    )
    report = compare_pin_net_pairs(repaired, truth)
    return ScoreResult(
        passed=report.f1 == 1.0,
        score=report.f1,
        metrics={"f1": report.f1, "precision": report.precision, "recall": report.recall},
        detail=f"proposed {proposed!r}, F1={report.f1:.4f}",
    )


def build_cases() -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    for designator, pin in (("R1", "2"), ("C2", "1"), ("D2", "1")):
        broken, net = broken_netlist(designator, pin)
        pin_ref = PinRef(designator, pin)
        cases.append(
            BenchmarkCase(
                id=f"restore-{designator}-{pin}",
                system="You are an EDA assistant. Reply with JSON only.",
                user=(
                    f"CASE: restore-{designator}-{pin}\n"
                    f"The netlist lost the connection of pin {designator}.{pin}. "
                    "Name the net it belongs to. Valid nets: "
                    + ", ".join(sorted(real_netlist().nets))
                ),
                expected=net,
                response_schema={
                    "type": "object",
                    "properties": {"net": {"type": "string"}},
                    "required": ["net"],
                },
                metadata={"broken": broken, "truth": real_netlist(), "pin_ref": pin_ref},
            )
        )
    return cases


# ---------------------------------------------------------------------------
# Scripted adapters (no network, no keys)
# ---------------------------------------------------------------------------


class ScriptedAdapter:
    """Plays a fixed model: correct, partly correct, or unavailable."""

    def __init__(self, behaviour: str, *, label: str) -> None:
        self.behaviour = behaviour
        self.label = label
        self.calls = 0

    def complete(
        self, system: str, user: str, response_schema: dict[str, Any] | None = None
    ) -> LlmResponse:
        self.calls += 1
        case_id = user.split("CASE:", 1)[1].split("\n", 1)[0].strip()
        if self.behaviour == "broken":
            raise LlmHttpError("provider unreachable (scripted)", status_code=503)
        valid = user.split("Valid nets:", 1)[1].strip().split(", ")
        truth = TRUTH_NETS[case_id]
        if self.behaviour == "perfect":
            answer = truth
        elif self.behaviour == "partial":
            # A plausible but wrong guess: it picks a net that exists on the board.
            answer = "SYS" if "SYS" in valid and truth != "SYS" else valid[0]
        else:
            answer = valid[0]
        text = json.dumps({"net": answer})
        parsed = json.loads(text)
        return LlmResponse(
            text=text,
            provider=self.label.split("/")[0],
            model=self.label.split("/", 1)[1],
            version="scripted-1.0",
            parsed=parsed,
            prompt_tokens=120,
            completion_tokens=12,
            total_tokens=132,
            latency_s=0.25,
            attempts=1,
        )


#: Ground truth for the scripted models: the net each broken pin belonged to.
TRUTH_NETS = {"restore-R1-2": "LEDN", "restore-C2-1": "THR_C", "restore-D2-1": "SYS"}


BEHAVIOURS = {
    "deepseek": "perfect",
    "qwen": "partial",
    "openai": "broken",
}


def demo_configs() -> list[ModelConfig]:
    configs = load_model_configs_from_text(MODEL_CONFIGS_YAML)
    return [configs[key] for key in ("deepseek/deepseek-chat", "qwen/qwen-plus", "openai/gpt-4o-mini")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument(
        "--print-config", action="store_true", help="print a real-provider config template and exit"
    )
    args = parser.parse_args()

    if args.print_config:
        print(MODEL_CONFIGS_YAML)
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = build_cases()
    print(f"Cases: {len(cases)} (netlist repair graded by connectivity F1)")
    for case in cases:
        print(f"  {case.id}: truth net = {case.expected}")

    configs = demo_configs()
    adapters = {
        config.provider: ScriptedAdapter(BEHAVIOURS[config.provider], label=config.label)
        for config in configs
    }
    runner = BenchmarkRunner(
        suite="netlist-repair-demo",
        adapter_factory=lambda config: adapters[config.provider],
        default_scorer=netlist_scorer,
        metadata={"offline": True, "note": "scripted adapters, not a model quality claim"},
    )
    report = runner.run(cases, configs)
    paths = report.write(out_dir, stem="netlist-repair-demo")

    print("\n" + report.to_markdown())
    print(f"JSON     : {paths['json']}")
    print(f"Markdown : {paths['markdown']}")

    by_provider = {model.config.provider: model for model in report.models}
    checks = {
        "perfect model scores 100%": by_provider["deepseek"].pass_rate == 1.0,
        "partial model scores below 100%": by_provider["qwen"].pass_rate < 1.0,
        "broken model is fully errored": by_provider["openai"].error_count == len(cases),
        "perfect model has F1 1.0": by_provider["deepseek"].metric_means.get("f1") == 1.0,
        "report files written": paths["json"].exists() and paths["markdown"].exists(),
        "markdown has comparison table": "## Comparison" in report.to_markdown(),
        "markdown lists errors": "## Errors" in report.to_markdown(),
        "no api key in report": "sk-" not in report.to_json(),
    }
    print("\n--- Checks ---")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    ok = all(checks.values())
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())