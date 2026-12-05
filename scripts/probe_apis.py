"""Read-only API probe for Week 1 CLI technical verification."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eda_core.cli import EdaCliClient, EdaCliError

cli = EdaCliClient.detect()
print("CLI:", cli.executable)
print("Doctor:", cli.doctor())
print("Mode:", cli.mode_query())

classes = [
    "DMT_Project",
    "DMT_Board",
    "DMT_Pcb",
    "LIB_Device",
    "SCH_SourcePrimitiveComponent",
    "SCH_SourceDocument",
    "SCH_Netlist",
    "PCB_PrimitivePolyline",
    "PCB_PrimitivePad",
    "PCB_PrimitiveComponent",
    "PCB_PrimitiveRegion",
    "PCB_PrimitiveLine",
    "PCB_Drc",
    "PCB_ManufactureData",
]

for cls_name in classes:
    try:
        v = cli.doc_api(cls_name)
        methods = [m["name"] for m in v.get("methods", [])]
        print(f"[OK] {cls_name} ({v.get('callPath')}): {methods}")
    except EdaCliError as e:
        print(f"[ERR] {cls_name}: {e}")

print("\n--- Key method signatures ---")
for cls_name, method in [
    ("LIB_Device", "getByLcscIds"),
    ("SCH_SourcePrimitiveComponent", "add"),
    ("SCH_Netlist", "getNetlist"),
    ("PCB_PrimitivePolyline", "create"),
    ("PCB_PrimitiveRegion", "create"),
    ("PCB_ManufactureData", "getGerberFile"),
    ("PCB_Drc", "check"),
]:
    try:
        v = cli.doc_api(cls_name, method)
        print(f"\n* {cls_name}.{method}:")
        print(json.dumps(v, ensure_ascii=False)[:700])
    except EdaCliError as e:
        print(f"* {cls_name}.{method}: ERROR {e}")
