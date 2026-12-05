"""Capture the real 555 project's JLCEDA netlist into tests/data (regenerable fixture).

Read-only with respect to the user's project: opens a headless session via the CLI
wrapper, activates each schematic page, waits for the canvas to settle, and writes the
raw netlist JSON to ``tests/data/netlist_555_page<N>.json`` so unit tests can run
offline against real 4.1.126 output.

Usage:
    python scripts/capture_netlist_555.py [--eprj3 <path>] [--exe <lceda-pro path>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eda_core.cli import EdaCliClient  # noqa: E402
from eda_core.netlist.parser import _OPEN_AND_READ_JS  # noqa: E402

DEFAULT_EPRJ3 = "C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3"
DATA = Path(__file__).resolve().parents[1] / "tests" / "data"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eprj3", default=DEFAULT_EPRJ3)
    parser.add_argument("--exe", default=None, help="explicit lceda-pro executable path")
    args = parser.parse_args()

    cli = EdaCliClient.detect(args.exe)
    print(f"CLI: {cli.executable}")
    path = args.eprj3.replace("\\", "/")
    print(f"Project: {path}")

    session = cli.open_session(path=path, headless=True)
    try:
        result = cli.invoke(session["sessionId"], _OPEN_AND_READ_JS, timeout_ms=180000)
    finally:
        cli.close_all_opened()

    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "netlists"}, ensure_ascii=False, indent=1
        )
    )

    DATA.mkdir(parents=True, exist_ok=True)
    netlists = result.get("netlists") or []
    if not netlists:
        print("RESULT: FAIL no netlist captured")
        return 1
    written = []
    for index, entry in enumerate(netlists):
        out = DATA / f"netlist_555_page{index}.json"
        out.write_text(entry.get("raw") or "", encoding="utf-8")
        written.append((str(out), len(entry.get("raw") or "")))
    for name, size in written:
        print(f"wrote {name} ({size} bytes)")
    print(f"RESULT: PASS captured {len(written)} page netlist(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())