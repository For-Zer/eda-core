"""Real-data verification for the geometry engine (Task 1.2).

Runs the whole geometry stack over the Gerber set that JLCEDA Pro 4.1.126 exported for
the real 呼吸灯板-555 project, and reports every measurement the task requires:

1. Parse all 12 production files (6 Gerber + 2 drill + drawing layers).
2. Assert the board outline dimensions to 0.02 mm and the exact drill inventory.
3. Cluster copper into nets and confirm top/bottom are bridged by plated holes while
   non-plated holes bridge nothing.
4. Render a board/panel overlay PNG and measure the maximum hole-centre error.
5. Check a generated panel against the JLC routing rules.

Writes a JSON report plus the overlay PNG. Exit code is non-zero if any check fails.

Usage:
    python scripts/verify_geometry_555.py [--gerber-dir <dir>] [--out <dir>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from shapely.geometry import Point, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eda_core.geometry import (  # noqa: E402
    BoardGeometry,
    HoleFeature,
    PanelGeometry,
    check_panel_dfm,
    extract_copper_nets,
    holes_from_drills,
    load_layer,
    minimum_slot_width,
    parse_excellon_file,
    render_overlay_png,
    sharp_corners,
)

DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "gerber_555"
OUT = Path(__file__).resolve().parents[1] / "output" / "geometry_555"

GERBER_EXPECTED = {
    "Gerber_TopLayer.GTL": {"flashes": 87, "strokes": 110},
    "Gerber_BottomLayer.GBL": {"flashes": 14, "strokes": 0},
    "Gerber_BoardOutlineLayer.GKO": {"flashes": 0, "strokes": 8},
    "Gerber_TopSilkscreenLayer.GTO": {"regions": 2},
    "Gerber_TopSolderMaskLayer.GTS": {"flashes": 87},
    "Gerber_TopPasteMaskLayer.GTP": {"regions": 38, "flashes": 39},
}


class Checks:
    """Collect pass/fail results so the script can report every check at once."""

    def __init__(self) -> None:
        self.results: list[dict[str, object]] = []

    def check(self, name: str, condition: bool, detail: str = "") -> bool:
        self.results.append({"name": name, "ok": bool(condition), "detail": detail})
        status = "PASS" if condition else "FAIL"
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
        return bool(condition)

    @property
    def ok(self) -> bool:
        return all(bool(item["ok"]) for item in self.results)

    def failures(self) -> list[dict[str, object]]:
        return [item for item in self.results if not item["ok"]]


def rounded_rect(x0: float, y0: float, x1: float, y1: float, radius: float):
    parts = [
        box(x0 + radius, y0, x1 - radius, y1),
        box(x0, y0 + radius, x1, y1 - radius),
    ]
    for cx, cy in (
        (x0 + radius, y0 + radius),
        (x1 - radius, y0 + radius),
        (x0 + radius, y1 - radius),
        (x1 - radius, y1 - radius),
    ):
        parts.append(Point(cx, cy).buffer(radius, quad_segs=32))
    return unary_union(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gerber-dir", default=str(DATA))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--max-center-error-mm", type=float, default=0.05)
    args = parser.parse_args()

    data_dir = Path(args.gerber_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = Checks()

    print(f"Gerber directory: {data_dir}\n")

    # ------------------------------------------------------------------
    print("1) Parse every production file")
    layers: dict[str, object] = {}
    for path in sorted(data_dir.iterdir()):
        if path.suffix.lower() not in {
            ".gko", ".gtl", ".gbl", ".gto", ".gbo", ".gts", ".gbs", ".gtp", ".gdd", ".gdl", ".drl"
        }:
            continue
        try:
            parsed = load_layer(path)
        except Exception as exc:  # noqa: BLE001
            checks.check(f"parse {path.name}", False, str(exc))
            continue
        layers[path.name] = parsed
        kind = type(parsed).__name__
        if kind == "DrillFile":
            print(
                f"  {path.name:<38} DRILL tools={parsed.tools} hits={len(parsed.hits)} "
                f"holes={len(parsed.holes())} slots={len(parsed.slots())} plated={parsed.plated}"
            )
        else:
            print(
                f"  {path.name:<38} GERBER geom={len(parsed.geometry)} "
                f"regions={len(parsed.regions)} flashes={len(parsed.flashes)} "
                f"strokes={len(parsed.strokes)} apertures={len(parsed.apertures)} "
                f"warnings={len(parsed.warnings)}"
            )
    checks.check("all 12 production files parsed", len(layers) >= 12, f"{len(layers)} files")

    no_warnings = all(not getattr(layer, "warnings", []) for layer in layers.values())
    checks.check("no parser warnings on real files", no_warnings)

    for name, expected in GERBER_EXPECTED.items():
        layer = layers.get(name)
        if layer is None:
            checks.check(f"inventory {name}", False, "missing")
            continue
        actual = {
            "flashes": len(layer.flashes),
            "strokes": len(layer.strokes),
            "regions": len(layer.regions),
        }
        matches = all(actual[key] == value for key, value in expected.items())
        checks.check(
            f"inventory {name}",
            matches,
            " ".join(f"{key}={actual[key]}(want {value})" for key, value in expected.items()),
        )

    # ------------------------------------------------------------------
    print("\n2) Board outline dimensions (<= 0.02 mm)")
    gko = layers["Gerber_BoardOutlineLayer.GKO"]
    outline = gko.centerline_outline()
    checks.check("outline traced", outline is not None)
    if outline is not None:
        bounds = outline.bounds
        print(f"  traced outline bounds: {tuple(round(v, 4) for v in bounds)}")
        checks.check(
            "outline is 100.00 x 64.00 mm",
            all(
                abs(actual - expected) <= 0.02
                for actual, expected in zip(bounds, (0.0, 0.0, 100.0, 64.0), strict=True)
            ),
            f"bounds={tuple(round(v, 3) for v in bounds)}",
        )
        checks.check(
            "outline area matches chamfered rectangle",
            abs(outline.area - 6387.5) <= 0.02,
            f"area={outline.area:.4f} mm^2 (expected 6387.5)",
        )
        corners = sharp_corners(outline, min_corner_radius_mm=0.01)
        print(f"  convex corners on the outline: {len(corners)} (exporter uses chamfers)")

    # ------------------------------------------------------------------
    print("\n3) Drill inventory")
    pth = parse_excellon_file(data_dir / "Drill_PTH_Through.DRL")
    npth = parse_excellon_file(data_dir / "Drill_NPTH_Through.DRL")
    checks.check("PTH file marked plated", pth.plated is True)
    checks.check("NPTH file marked non-plated", npth.plated is False)
    checks.check("PTH tools are 0.6 and 1.0 mm", pth.tools == {"T01": 0.6, "T02": 1.0}, str(pth.tools))
    checks.check(
        "PTH 8 round holes + 6 G85 slots",
        len(pth.holes()) == 8 and len(pth.slots()) == 6,
        f"holes={len(pth.holes())} slots={len(pth.slots())}",
    )
    checks.check(
        "NPTH has 2 mounting holes at d=0.70 mm",
        len(npth.hits) == 2 and abs(npth.hits[0].diameter_mm - 0.70002) < 1e-6,
        f"hits={[hit.to_dict() for hit in npth.hits]}",
    )
    slot_geometry_ok = all(hit.geometry.area > 0 for hit in pth.slots())
    checks.check("every slot has non-zero geometry", slot_geometry_ok)

    # ------------------------------------------------------------------
    print("\n4) Copper connectivity")
    gtl = layers["Gerber_TopLayer.GTL"]
    gbl = layers["Gerber_BottomLayer.GBL"]
    nets = extract_copper_nets(gtl, gbl, pth)
    print(f"  copper nets: {len(nets)}")
    for net in nets[:6]:
        info = net.to_dict()
        print(
            f"    net#{info['id']:<2} pads={info['pad_count']:<3} "
            f"features={info['feature_count']:<3} layers={info['layers']} "
            f"drills={info['drill_count']} area={info['area_mm2']}"
        )
    checks.check("copper clusters into a manageable net count", 5 < len(nets) < 150, f"{len(nets)} nets")
    checks.check(
        "largest net holds several pads",
        bool(nets) and nets[0].pad_count >= 2,
        f"largest pad_count={nets[0].pad_count if nets else 0}",
    )
    two_layer = [net for net in nets if len(net.layers) == 2]
    checks.check(
        "plated holes bridge top and bottom copper",
        bool(two_layer),
        f"{len(two_layer)} nets span both layers",
    )
    combined = type(pth)(plated=True, hits=[*pth.hits, *npth.hits], tools=dict(pth.tools))
    with_npth = extract_copper_nets(gtl, gbl, combined)
    checks.check(
        "non-plated holes bridge nothing",
        len(with_npth) == len(nets),
        f"{len(nets)} -> {len(with_npth)} nets when NPTH hits are added",
    )

    # ------------------------------------------------------------------
    print("\n5) Overlay render + hole-centre error")
    board = BoardGeometry(
        name="呼吸灯板-555",
        outline=outline,
        pads=[geometry for _code, _x, _y, geometry in gtl.flashes],
        holes=holes_from_drills(pth) + holes_from_drills(npth),
        silkscreen=layers["Gerber_TopSilkscreenLayer.GTO"].usable_geometry(),
    )
    checks.check("board exposes every drilled opening", len(board.holes) == 16, f"{len(board.holes)} holes")

    panel_outline = box(0, 0, 100, 64)
    panel_cutouts = [
        Point(hole.x, hole.y).buffer(hole.diameter_mm / 2 + 0.1, quad_segs=32)
        for hole in board.holes
    ]
    panel_cutouts.append(rounded_rect(69.7, 35.8, 78.7, 37.1, 0.4))
    panel = PanelGeometry(
        name="555-panel",
        outline=panel_outline,
        cutouts=panel_cutouts,
        holes=[
            HoleFeature(hole.x, hole.y, hole.diameter_mm, source="panel") for hole in board.holes
        ],
    )
    overlay_path = out_dir / "overlay_555.png"
    overlay = render_overlay_png(
        board, panel, overlay_path, dpi=200, title="呼吸灯板-555 / panel overlay"
    )
    print(f"  overlay PNG: {overlay_path} ({overlay_path.stat().st_size} bytes)")
    print(
        f"  matched holes: {len(overlay.hole_matching.matches)}  "
        f"max centre error: {overlay.max_center_error_mm:.6f} mm  "
        f"mean: {overlay.hole_matching.mean_center_error_mm:.6f} mm"
    )
    checks.check("overlay PNG written", overlay_path.exists() and overlay_path.stat().st_size > 20_000)
    checks.check(
        "max hole-centre error within tolerance",
        overlay.max_center_error_mm <= args.max_center_error_mm,
        f"{overlay.max_center_error_mm:.6f} mm <= {args.max_center_error_mm} mm",
    )
    checks.check(
        "all 16 board holes matched",
        len(overlay.hole_matching.matches) == 16,
        f"{len(overlay.hole_matching.matches)} matched",
    )

    # ------------------------------------------------------------------
    print("\n6) Panel DFM")
    # This synthetic panel reproduces every board hole with a uniform 0.1 mm growth and adds a
    # slot beside them, so it now (correctly) reports advisory warnings where that growth leaves
    # narrow ribs.  DFM acceptance is "no error", not "no issue": warnings are information for
    # the designer, errors are a rejected part.
    good_issues = check_panel_dfm([panel_outline], panel_cutouts)
    good_errors = [issue for issue in good_issues if issue.severity == "error"]
    good_warnings = [issue for issue in good_issues if issue.severity == "warning"]
    checks.check(
        "generated panel passes DFM (no errors)",
        good_errors == [],
        f"{len(good_errors)} error(s), {len(good_warnings)} warning(s)",
    )
    for warning in good_warnings:
        print(f"  [note] warning / {warning.code}: {warning.message}")

    bad_slot = box(10, 10, 10.5, 30)
    bad_issues = check_panel_dfm([panel_outline], [bad_slot])
    checks.check(
        "0.5 mm slot is rejected",
        any(issue.code == "min_slot_width" for issue in bad_issues),
        f"measured {minimum_slot_width(bad_slot):.3f} mm",
    )
    bad_corner = box(10, 10, 30, 20)
    corner_issues = check_panel_dfm([panel_outline], [bad_corner])
    checks.check(
        "sharp corners are rejected",
        sum(1 for issue in corner_issues if issue.code == "sharp_inner_corner") == 4,
        f"{sum(1 for issue in corner_issues if issue.code == 'sharp_inner_corner')} corners",
    )
    half_mm_fillet = rounded_rect(10, 10, 40, 20, 0.2)
    fillet_issues = [i for i in check_panel_dfm([panel_outline], [half_mm_fillet]) if i.code == "sharp_inner_corner"]
    checks.check("0.2 mm fillet is rejected against a 0.4 mm rule", bool(fillet_issues), f"{len(fillet_issues)} issues")

    # FR4 bridge rules, on synthetic geometry with a known rib width.
    rib_panel = [box(0, 0, 100, 64)]
    rib_046 = check_panel_dfm(rib_panel, [rounded_rect(10, 20, 30, 40, 0.5), rounded_rect(30.46, 20, 50, 40, 0.5)])
    checks.check(
        "0.46 mm rib is rejected as a thin FR4 bridge",
        any(issue.code == "thin_cutout_bridge" and issue.severity == "error" for issue in rib_046),
        f"{[issue.code for issue in rib_046 if 'bridge' in issue.code]}",
    )
    rib_100 = check_panel_dfm(rib_panel, [rounded_rect(10, 20, 30, 40, 0.5), rounded_rect(31.0, 20, 50, 40, 0.5)])
    checks.check(
        "1.0 mm rib is reported as a narrow-bridge warning",
        any(issue.code == "narrow_cutout_bridge" and issue.severity == "warning" for issue in rib_100),
        f"{[issue.code for issue in rib_100 if 'bridge' in issue.code]}",
    )
    rib_200 = check_panel_dfm(rib_panel, [rounded_rect(10, 20, 30, 40, 0.5), rounded_rect(32.0, 20, 50, 40, 0.5)])
    checks.check(
        "2.0 mm rib passes",
        not [issue for issue in rib_200 if "bridge" in issue.code],
        f"{[issue.code for issue in rib_200 if 'bridge' in issue.code]}",
    )
    edge_thin = check_panel_dfm([box(0, 0, 100, 64)], [rounded_rect(0.4, 20, 20, 40, 0.5)])
    checks.check(
        "0.4 mm material to the panel edge is rejected",
        any(issue.code == "thin_edge_bridge" and issue.severity == "error" for issue in edge_thin),
        f"{[issue.code for issue in edge_thin if 'edge' in issue.code]}",
    )

    # ------------------------------------------------------------------
    report = {
        "gerber_dir": str(data_dir).replace("\\", "/"),
        "files_parsed": sorted(layers),
        "outline_bounds": [round(v, 4) for v in outline.bounds] if outline is not None else None,
        "outline_area_mm2": round(outline.area, 4) if outline is not None else None,
        "pth": {
            "tools": pth.tools,
            "holes": len(pth.holes()),
            "slots": len(pth.slots()),
            "by_diameter": {str(k): v for k, v in pth.by_diameter().items()},
        },
        "npth": {"tools": npth.tools, "hits": [hit.to_dict() for hit in npth.hits]},
        "copper_nets": {
            "count": len(nets),
            "two_layer_count": len(two_layer),
            "nets": [net.to_dict() for net in nets],
        },
        "overlay": overlay.to_dict(),
        "dfm": {
            "panel_issues": [issue.to_dict() for issue in good_issues],
            "narrow_slot": [issue.to_dict() for issue in bad_issues],
            "sharp_corner": [issue.to_dict() for issue in corner_issues],
            "small_fillet": [issue.to_dict() for issue in fillet_issues],
        },
        "checks": checks.results,
    }
    report_path = out_dir / "verify_geometry_555.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReport: {report_path}")

    print("\n=== Summary ===")
    passed = sum(1 for item in checks.results if item["ok"])
    print(f"{passed}/{len(checks.results)} checks passed")
    for failure in checks.failures():
        print(f"  FAILED: {failure['name']} — {failure['detail']}")
    print(f"\nRESULT: {'PASS' if checks.ok else 'FAIL'}")
    return 0 if checks.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())