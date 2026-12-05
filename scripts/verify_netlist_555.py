"""Integration check: export the real 555 project's netlist through the live CLI.

Task 1.1 deliverable.  Headlessly opens the real 呼吸灯板-555.eprj3 project, exports
the JLCEDA netlist via ``export_netlist_from_project`` (which drives the CLI and always
destroys its session), then prints component/net counts and a self-comparison F1 that
must be exactly 1.0.

Usage:
    python scripts/verify_netlist_555.py [--eprj3 <path>] [--json <out.json>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eda_core.cli import EdaCliClient  # noqa: E402
from eda_core.netlist import (  # noqa: E402
    compare_pin_net_pairs,
    export_netlist_from_project,
    is_topologically_equivalent,
)

DEFAULT_EPRJ3 = "C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eprj3", default=DEFAULT_EPRJ3, help="path to the .eprj3 project")
    parser.add_argument(
        "--json",
        default=str(
            Path(__file__).resolve().parents[1] / "tests" / "data" / "verify_netlist_555.json"
        ),
        help="where to write the JSON report",
    )
    args = parser.parse_args()

    cli = EdaCliClient.detect()
    print(f"CLI: {cli.executable}")
    print(f"Project: {args.eprj3}")

    graph = export_netlist_from_project(cli, args.eprj3)
    graph.validate()

    print("\n--- Exported canonical netlist ---")
    print(f"components : {len(graph.components)}")
    print(f"nets       : {len(graph.nets)}")
    print(f"connected  : {len(graph.pins())} pins")
    print(f"isolated   : {len(graph.isolated_pins())} pins")
    print(f"net sizes  : {graph.net_sizes()}")
    print(f"pages      : {[p.get('page') for p in graph.metadata.get('pages', [])]}")
    if graph.metadata.get("empty_pages"):
        print(f"empty pages: {graph.metadata['empty_pages']}")

    print("\n--- Largest nets ---")
    for net, pins in sorted(graph.nets.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:8]:
        sample = ", ".join(str(p) for p in sorted(pins)[:6])
        more = " ..." if len(pins) > 6 else ""
        print(f"  {net:<10} {len(pins):>2} pins: {sample}{more}")

    print("\n--- Component sample ---")
    for designator in sorted(graph.components)[:10]:
        comp = graph.components[designator]
        print(
            f"  {comp.designator:<5} {comp.name:<22} value={comp.value!s:<10} "
            f"lcsc={comp.lcsc_id!s:<12} fp={comp.footprint!s:<24} pins={len(comp.pins)}"
        )

    report = compare_pin_net_pairs(graph, graph)
    print("\n--- Self comparison (must be F1 = 1.0) ---")
    print(f"  F1        = {report.f1}")
    print(f"  precision = {report.precision}")
    print(f"  recall    = {report.recall}")
    print(
        f"  matched_nets = {report.matched_nets}/{report.comparable_net_count} "
        f"(of {report.truth_net_count} truth nets)"
    )
    print(f"  topologically equivalent = {is_topologically_equivalent(graph, graph)}")

    payload = {
        "eprj3": args.eprj3.replace("\\", "/"),
        "cli_version": cli.doctor().get("bridgeVersion"),
        "components": len(graph.components),
        "nets": len(graph.nets),
        "connected_pins": len(graph.pins()),
        "isolated_pins": len(graph.isolated_pins()),
        "net_sizes": {str(k): v for k, v in graph.net_sizes().items()},
        "pages": graph.metadata.get("pages"),
        "export": graph.metadata.get("export"),
        "self_comparison": report.to_dict(),
        "topologically_equivalent": is_topologically_equivalent(graph, graph),
        "netlist": graph.to_dict(),
    }
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReport written: {out}")

    ok = report.f1 == 1.0 and report.precision == 1.0 and report.recall == 1.0
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'} (self-comparison F1 = {report.f1})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())