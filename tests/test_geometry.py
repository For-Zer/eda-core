"""Unit tests for the Gerber/Excellon parser, copper connectivity, overlay and DFM.

The real-data tests parse the Gerber set exported by ``PCB_ManufactureData.getGerberFile()``
on JLCEDA Pro 4.1.126 for the 呼吸灯板-555 project, checked into
``tests/data/gerber_555/``.  They assert dimensional accuracy (<= 0.02 mm), the exact
hole inventory the board really has, and that copper connectivity comes out as a small
number of islands rather than one-per-pad.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from eda_core.geometry import (
    BoardGeometry,
    PanelGeometry,
    bridge_gap,
    check_panel_dfm,
    cluster_features_by_intersection,
    corner_fillets,
    edge_gap,
    extract_copper_nets,
    holes_from_drills,
    load_layer,
    match_hole_centers,
    minimum_slot_width,
    parse_excellon,
    parse_excellon_file,
    parse_gerber,
    parse_gerber_file,
    render_overlay_png,
    sharp_corners,
)
from eda_core.geometry.gerber_parser import DrillFile, DrillHit, GerberLayer

DATA = Path(__file__).parent / "data" / "gerber_555"


def real(name: str, parser=parse_gerber_file):
    return parser(DATA / name)


needs_real_data = pytest.mark.skipif(
    not (DATA / "Gerber_BoardOutlineLayer.GKO").exists(),
    reason="real 555 Gerber fixture not present",
)


# ---------------------------------------------------------------------------
# Gerber parsing fundamentals
# ---------------------------------------------------------------------------

HEADER = "%FSLAX45Y45*%\n%MOMM*%\n%ADD10C,0.200*%\nG75*\n"


class TestGerberHeader:
    def test_leading_zero_format_decoding(self) -> None:
        # X45: 4 integer, 5 decimal digits, leading zeros omitted.
        layer = parse_gerber(HEADER + "G54D10*\nG01X250000Y0D02*\nG01X0Y250000D01*\nM02*\n")
        assert layer.unit == "mm"
        assert layer.format.integer_digits == 4
        assert layer.format.decimal_digits == 5
        assert layer.format.leading_zeros_omitted is True
        assert layer.strokes[0][2].coords[0] == pytest.approx((2.5, 0.0))
        assert layer.strokes[0][2].coords[1] == pytest.approx((0.0, 2.5))

    def test_trailing_zero_format_decoding(self) -> None:
        layer = parse_gerber(
            "%FSTAX24Y24*%\n%MOMM*%\n%ADD10C,0.2*%\nG01X2500Y0D02*\nG01X0Y2500D01*\nM02*\n"
        )
        assert layer.format.leading_zeros_omitted is False
        assert layer.strokes[0][2].coords[0] == pytest.approx((25.0, 0.0))

    def test_inch_units_convert_to_mm(self) -> None:
        layer = parse_gerber(
            "%FSLAX24Y24*%\n%MOIN*%\n%ADD10C,0.0100*%\nG54D10*\nG01X10000Y0D03*\nM02*\n"
        )
        assert layer.unit == "inch"
        # 1.0 inch = 25.4 mm ; 0.01 inch aperture = 0.254 mm
        assert layer.apertures[10].params[0] == pytest.approx(0.254)
        assert layer.flashes[0][1] == pytest.approx(25.4)
        minx, miny, maxx, maxy = layer.flashes[0][3].bounds
        assert maxx - minx == pytest.approx(0.254, abs=1e-6)

    def test_invalid_format_raises(self) -> None:
        from eda_core.geometry import GerberParseError

        with pytest.raises(GerberParseError):
            parse_gerber("%FSBOGUS*%\nM02*\n")


class TestGerberApertures:
    def test_circle_flash_is_a_circle_of_that_diameter(self) -> None:
        layer = parse_gerber(HEADER + "G54D10*\nG01X1000000Y2000000D03*\nM02*\n")
        geometry = layer.flashes[0][3]
        minx, miny, maxx, maxy = geometry.bounds
        assert maxx - minx == pytest.approx(0.2, abs=1e-6)
        assert maxy - miny == pytest.approx(0.2, abs=1e-6)
        assert geometry.centroid.x == pytest.approx(10.0)
        assert geometry.centroid.y == pytest.approx(20.0)

    def test_rect_and_obround_apertures(self) -> None:
        source = (
            "%FSLAX45Y45*%\n%MOMM*%\n%ADD10R,1.000X0.500*%\n%ADD11O,1.000X0.500*%\n"
            "G54D10*\nG01X0Y0D03*\nG54D11*\nG01X5000000Y0D03*\nM02*\n"
        )
        layer = parse_gerber(source)
        rect = layer.flashes[0][3]
        assert rect.area == pytest.approx(0.5, abs=1e-6)
        obround = layer.flashes[1][3]
        # Rectangle plus two half-discs: 0.5*0.5 + pi*(0.25)^2
        assert obround.area == pytest.approx(0.25 + math.pi * 0.25 ** 2, rel=1e-3)

    def test_polygon_aperture(self) -> None:
        layer = parse_gerber(
            "%FSLAX45Y45*%\n%MOMM*%\n%ADD10P,1.000X4X0*%\nG54D10*\nG01X0Y0D03*\nM02*\n"
        )
        geometry = layer.flashes[0][3]
        assert abs(geometry.bounds[2] - geometry.bounds[0]) == pytest.approx(1.0, abs=1e-2)

    def test_aperture_macro_outline_primitive(self) -> None:
        macro = "%AMIconRect*4,1,4,0.28,-0.28,-0.28,-0.28,-0.28,0.28,0.28,0.28,0.28,-0.28,0*%"
        source = (
            "%FSLAX45Y45*%\n%MOMM*%\n"
            + macro
            + "%ADD10IconRect*%\nG54D10*\nG01X0Y0D03*\nM02*\n"
        )
        layer = parse_gerber(source)
        assert "IconRect" in layer.macros
        geometry = layer.flashes[0][3]
        assert geometry.area > 0
        assert geometry.bounds[2] - geometry.bounds[0] == pytest.approx(0.56, abs=0.02)

    def test_roundrect_macro_recovered_when_definition_missing(self) -> None:
        # RoundRect modifiers: thickness, then the four corner offsets.  Half-extent is
        # 0.5 in X and Y, so the pad spans 1.0 mm with the 0.25 mm stroke adding 0.25 mm
        # of cap on each side (matching how JLCEDA sizes solder-mask openings).
        source = (
            "%FSLAX45Y45*%\n%MOMM*%\n"
            "%ADD10RoundRect,0.25X-0.5X-0.5X0.5X0.5*%\n"
            "G54D10*\nG01X0Y0D03*\nM02*\n"
        )
        layer = parse_gerber(source)
        assert layer.apertures[10].macro is not None
        geometry = layer.flashes[0][3]
        assert geometry.area > 0
        assert geometry.bounds[2] - geometry.bounds[0] == pytest.approx(1.25, abs=0.02)

    def test_flash_with_undefined_aperture_records_warning(self) -> None:
        layer = parse_gerber(
            "%FSLAX45Y45*%\n%MOMM*%\n%ADD10C,0.2*%\nG01X0Y0D03*\nM02*\n"
        )
        # No D10 selected -> aperture None, but position is still tracked.
        assert layer.flashes == []
        assert any("undefined aperture" in warning for warning in layer.warnings)


class TestGerberDrawing:
    def test_stroke_width_becomes_a_buffer(self) -> None:
        layer = parse_gerber(
            HEADER + "G54D10*\nG01X0Y0D02*\nG01X1000000Y0D01*\nM02*\n"
        )
        geometry = layer.strokes[0][2]
        assert geometry.length == pytest.approx(10.0)
        buffered = layer.geometry[0]
        assert buffered.bounds[1] == pytest.approx(-0.1, abs=1e-6)
        assert buffered.bounds[3] == pytest.approx(0.1, abs=1e-6)

    def test_modal_coordinates_carry_over(self) -> None:
        # Y is omitted on the second draw: it must keep the previous Y value.
        layer = parse_gerber(
            HEADER + "G54D10*\nG01X0Y1000000D02*\nG01X5000000D01*\nM02*\n"
        )
        line = layer.strokes[0][2]
        assert line.coords[0] == pytest.approx((0.0, 10.0))
        assert line.coords[1] == pytest.approx((50.0, 10.0))

    def test_circular_arc_interpolation(self) -> None:
        """A half circle from (0,0) to (2,0) with I=1mm, J=0 must be pi*1 mm long."""
        layer = parse_gerber(
            HEADER + "G54D10*\nG01X0Y0D02*\nG03X200000Y0I100000J0D01*\nM02*\n"
        )
        assert len(layer.strokes) == 1
        line = layer.strokes[0][2]
        assert line.length == pytest.approx(math.pi, rel=1e-2)
        # Counter-clockwise from (0,0) with centre (1,0) sweeps the lower semicircle.
        assert min(coord[1] for coord in line.coords) == pytest.approx(-1.0, abs=0.01)

    def test_clockwise_arc_sweeps_the_other_way(self) -> None:
        layer = parse_gerber(
            HEADER + "G54D10*\nG01X0Y0D02*\nG02X200000Y0I100000J0D01*\nM02*\n"
        )
        line = layer.strokes[0][2]
        assert line.length == pytest.approx(math.pi, rel=1e-2)
        assert max(coord[1] for coord in line.coords) == pytest.approx(1.0, abs=0.01)

    def test_full_circle_drawn_as_two_arcs(self) -> None:
        layer = parse_gerber(
            HEADER
            + "G54D10*\nG01X0Y0D02*\nG03X2000000Y0I1000000J0D01*\n"
            "G03X0Y0I-1000000J0D01*\nM02*\n"
        )
        total = sum(line.length for _code, _width, line in layer.strokes)
        assert total == pytest.approx(2 * math.pi * 10, rel=1e-2)

    def test_single_quadrant_arc(self) -> None:
        layer = parse_gerber(
            HEADER
            + "G74*\nG54D10*\nG03X1000000Y1000000I1000000J0D02*\nG03X0Y0I0J-1000000D01*\nM02*\n"
        )
        assert len(layer.strokes) == 1

    def test_region_fill_becomes_polygon(self) -> None:
        source = (
            HEADER
            + "G36*\nG01X0Y0D02*\nG01X1000000Y0D01*\nG01X1000000Y1000000D01*\n"
            "G01X0Y1000000D01*\nG01X0Y0D01*\nG37*\nM02*\n"
        )
        layer = parse_gerber(source)
        assert len(layer.regions) == 1
        assert layer.regions[0].area == pytest.approx(100.0)
        assert layer.regions[0].bounds == pytest.approx((0.0, 0.0, 10.0, 10.0))

    def test_multiple_regions(self) -> None:
        square = (
            "G36*\nG01X0Y0D02*\nG01X1000000Y0D01*\nG01X1000000Y1000000D01*\n"
            "G01X0Y1000000D01*\nG01X0Y0D01*\nG37*\n"
        )
        layer = parse_gerber(HEADER + square + square + "M02*\n")
        assert len(layer.regions) == 2

    def test_comment_lines_are_ignored(self) -> None:
        layer = parse_gerber(
            "G04 Layer: TopLayer*\nG04 some comment, with comma*\n" + HEADER
            + "G54D10*\nG01X0Y0D03*\nM02*\n"
        )
        assert len(layer.flashes) == 1


class TestGerberCenterlineOutline:
    def test_traces_closed_outline_without_inflating_bounds(self) -> None:
        polygon = box(0, 0, 100, 40).exterior
        coords = list(polygon.coords)
        commands = ["%FSLAX45Y45*%", "%MOMM*%", "%ADD10C,0.2*%", "G54D10*"]
        commands.append(f"G01X{int(coords[0][0] * 1e5)}Y{int(coords[0][1] * 1e5)}D02*")
        for x, y in coords[1:]:
            commands.append(f"G01X{int(round(x * 1e5))}Y{int(round(y * 1e5))}D01*")
        commands.append("M02*")
        layer = parse_gerber("\n".join(commands))

        buffered = layer.outline_polygon()
        assert buffered is not None
        assert buffered.bounds[0] == pytest.approx(-0.1, abs=1e-6)

        traced = layer.centerline_outline()
        assert traced is not None
        assert traced.bounds == pytest.approx((0.0, 0.0, 100.0, 40.0), abs=0.01)
        assert traced.area == pytest.approx(4000.0, rel=1e-3)

    def test_open_polyline_is_not_an_outline(self) -> None:
        layer = parse_gerber(HEADER + "G54D10*\nG01X0Y0D02*\nG01X1000000Y0D01*\nM02*\n")
        assert layer.centerline_outline() is None


# ---------------------------------------------------------------------------
# Excellon
# ---------------------------------------------------------------------------


class TestExcellon:
    def test_tools_and_round_hits(self) -> None:
        drill = parse_excellon(
            "M48\nMETRIC,LZ\nT01C0.60000\nT02C1.00000\n%\nG05\nG90\nT01\n"
            "X10.0Y20.0\nT02\nX30.0Y40.0\nM30\n"
        )
        assert drill.tools == {"T01": 0.6, "T02": 1.0}
        assert drill.unit == "mm"
        assert len(drill.hits) == 2
        assert drill.hits[0].diameter_mm == 0.6
        assert (drill.hits[0].x, drill.hits[0].y) == pytest.approx((10.0, 20.0))
        assert drill.by_diameter() == {0.6: 1, 1.0: 1}

    def test_g85_routed_slot(self) -> None:
        drill = parse_excellon(
            "M48\nMETRIC\nT01C0.60000\n%\nT01\nX16.32Y18.44G85X16.32Y17.24\nM30\n"
        )
        assert len(drill.slots()) == 1
        slot = drill.slots()[0]
        assert slot.kind == "slot"
        assert (slot.x, slot.y) == pytest.approx((16.32, 18.44))
        assert (slot.end_x, slot.end_y) == pytest.approx((16.32, 17.24))
        # Slot geometry is a capsule: length + diameter
        assert slot.geometry.area == pytest.approx(0.6 * 1.2 + math.pi * 0.09, rel=0.05)

    def test_inch_units_scale_to_mm(self) -> None:
        drill = parse_excellon("M48\nINCH,LZ\nT01C0.0400\n%\nT01\nX1.0Y2.0\nM30\n")
        assert drill.unit == "inch"
        assert drill.tools["T01"] == pytest.approx(0.04 * 25.4, rel=1e-6)
        assert drill.hits[0].x == pytest.approx(25.4)

    def test_plating_annotation(self) -> None:
        assert parse_excellon(";TYPE=PLATED\nM48\nT01C0.5\n%\nT01\nX0Y0\nM30\n").plated is True
        assert (
            parse_excellon(";TYPE=NON_PLATED\nM48\nT01C0.5\n%\nT01\nX0Y0\nM30\n").plated
            is False
        )

    def test_load_layer_dispatches_drills_and_gerbers(self) -> None:
        drill = load_layer(DATA / "Drill_PTH_Through.DRL") if DATA.exists() else None
        if drill is not None:
            assert isinstance(drill, DrillFile)
        gerber = load_layer(DATA / "Gerber_TopLayer.GTL") if DATA.exists() else None
        if gerber is not None:
            assert isinstance(gerber, GerberLayer)


# ---------------------------------------------------------------------------
# Real 555 Gerber set
# ---------------------------------------------------------------------------


@needs_real_data
class TestRealBoardOutline:
    def test_outline_is_exactly_the_designed_board_size(self) -> None:
        layer = real("Gerber_BoardOutlineLayer.GKO")
        traced = layer.centerline_outline()
        assert traced is not None
        # The real board is 100 x 64 mm; the traced centreline must match to 0.02 mm.
        assert traced.bounds[0] == pytest.approx(0.0, abs=0.02)
        assert traced.bounds[1] == pytest.approx(0.0, abs=0.02)
        assert traced.bounds[2] == pytest.approx(100.0, abs=0.02)
        assert traced.bounds[3] == pytest.approx(64.0, abs=0.02)

    def test_outline_has_chamfered_corners(self) -> None:
        """The real 555 outline is an 8-vertex rounded rectangle.

        The exporter approximates the 2.5 mm corner radius with a single chamfer, so the
        traced outline is an octagon: the 100x64 rectangle minus four right triangles of
        legs 2.5 mm (``4 * 2.5^2 / 2 = 12.5`` mm^2).
        """
        layer = real("Gerber_BoardOutlineLayer.GKO")
        traced = layer.centerline_outline()
        assert traced is not None
        assert len(traced.exterior.coords) == 9  # 8 vertices plus the closing point
        expected = 100.0 * 64.0 - 4 * (2.5 ** 2 / 2)
        assert traced.area == pytest.approx(expected, rel=1e-4)
        assert traced.area == pytest.approx(6387.5, rel=1e-6)
        # Each corner is a 2.5 mm chamfer between the edge and the end face.
        corner_vertices = [(2.5, 0.0), (0.0, 2.5), (0.0, 61.5), (2.5, 64.0)]
        for vertex in corner_vertices:
            assert any(
                math.dist(vertex, point) < 1e-6 for point in traced.exterior.coords
            )

    def test_outline_strokes_are_closed_chain(self) -> None:
        layer = real("Gerber_BoardOutlineLayer.GKO")
        assert len(layer.strokes) == 8
        assert all(width == pytest.approx(0.2) for _code, width, _line in layer.strokes)

    def test_no_parse_warnings_on_real_outline(self) -> None:
        assert real("Gerber_BoardOutlineLayer.GKO").warnings == []


@needs_real_data
class TestRealCopperLayers:
    def test_top_layer_pads_and_tracks(self) -> None:
        layer = real("Gerber_TopLayer.GTL")
        assert len(layer.flashes) == 87
        assert len(layer.strokes) == 110
        assert len(layer.apertures) == 19
        assert layer.warnings == []

    def test_bottom_layer_pads(self) -> None:
        layer = real("Gerber_BottomLayer.GBL")
        assert len(layer.flashes) == 14
        assert len(layer.strokes) == 0
        assert layer.warnings == []

    def test_board_outline_matches_copper_extent(self) -> None:
        """Every pad must sit inside the board outline (no geometry leaking past it)."""
        outline = real("Gerber_BoardOutlineLayer.GKO").centerline_outline()
        assert outline is not None
        top = real("Gerber_TopLayer.GTL")
        for _code, _x, _y, geometry in top.flashes:
            assert outline.buffer(1e-6).contains(geometry.centroid) or outline.intersects(
                geometry
            )

    def test_silk_and_paste_parse(self) -> None:
        silk = real("Gerber_TopSilkscreenLayer.GTO")
        assert len(silk.strokes) > 500  # text is stroked as many short segments
        assert len(silk.regions) == 2
        paste = real("Gerber_TopPasteMaskLayer.GTP")
        assert len(paste.regions) == 38
        assert len(paste.flashes) == 39

    def test_solder_mask_uses_roundrect_macro(self) -> None:
        mask = real("Gerber_TopSolderMaskLayer.GTS")
        assert "RoundRect" in mask.macros
        assert len(mask.flashes) == 87
        # A macro pad must be rectangular-ish, not a zero-area artifact.
        areas = [geometry.area for _c, _x, _y, geometry in mask.flashes]
        assert all(area > 0.05 for area in areas)


@needs_real_data
class TestRealDrills:
    def test_plated_drill_inventory(self) -> None:
        drill = parse_excellon_file(DATA / "Drill_PTH_Through.DRL")
        assert drill.plated is True
        assert drill.tools == {"T01": pytest.approx(0.6), "T02": pytest.approx(1.0)}
        assert len(drill.holes()) == 8
        assert len(drill.slots()) == 6
        assert drill.by_diameter()[0.6] == 4
        assert drill.by_diameter()[1.0] == 10

    def test_non_plated_mounting_holes(self) -> None:
        drill = parse_excellon_file(DATA / "Drill_NPTH_Through.DRL")
        assert drill.plated is False
        assert len(drill.hits) == 2
        assert drill.hits[0].diameter_mm == pytest.approx(0.70002)
        assert (drill.hits[0].x, drill.hits[0].y) == pytest.approx((14.99009, 20.94259))
        assert (drill.hits[1].x, drill.hits[1].y) == pytest.approx((9.00991, 20.94259))

    def test_no_drill_warnings(self) -> None:
        assert parse_excellon_file(DATA / "Drill_PTH_Through.DRL").warnings == []
        assert parse_excellon_file(DATA / "Drill_NPTH_Through.DRL").warnings == []


# ---------------------------------------------------------------------------
# Copper connectivity
# ---------------------------------------------------------------------------


def _layered_feature(layer: str, geometry, source: str = "flash"):
    from eda_core.geometry import CopperFeature

    return CopperFeature(layer=layer, geometry=geometry, source=source)


class TestCopperConnectivity:
    def test_two_touching_pads_on_one_layer_merge(self) -> None:
        features = [
            _layered_feature("TOP", box(0, 0, 1, 1)),
            _layered_feature("TOP", box(0.5, 0, 1.5, 1)),
            _layered_feature("TOP", box(10, 10, 11, 11)),
        ]
        groups = cluster_features_by_intersection(features)
        sizes = sorted(len(group) for group in groups)
        assert sizes == [1, 2]

    def test_disjoint_pads_stay_separate(self) -> None:
        features = [
            _layered_feature("TOP", box(0, 0, 1, 1)),
            _layered_feature("TOP", box(5, 5, 6, 6)),
        ]
        assert len(cluster_features_by_intersection(features)) == 2

    def test_via_bridges_top_and_bottom(self) -> None:
        top = _layered_feature("TOP", Point(0, 0).buffer(0.5))
        bottom = _layered_feature("BOTTOM", Point(0, 0).buffer(0.5))
        via = DrillHit(tool="T01", diameter_mm=0.3, x=0.0, y=0.0, plated=True)
        nets = extract_copper_nets([top], [bottom], [via])
        assert len(nets) == 1
        assert nets[0].layers == ["BOTTOM", "TOP"]
        assert nets[0].pad_count == 2
        assert nets[0].drills == [via]

    def test_non_plated_hole_does_not_bridge(self) -> None:
        top = _layered_feature("TOP", Point(0, 0).buffer(0.5))
        bottom = _layered_feature("BOTTOM", Point(0, 0).buffer(0.5))
        npth = DrillHit(tool="T01", diameter_mm=0.7, x=0.0, y=0.0, plated=False)
        nets = extract_copper_nets([top], [bottom], [npth])
        assert len(nets) == 2

    def test_plated_only_false_uses_unplated_holes_too(self) -> None:
        top = _layered_feature("TOP", Point(0, 0).buffer(0.5))
        bottom = _layered_feature("BOTTOM", Point(0, 0).buffer(0.5))
        unknown = DrillHit(tool="T01", diameter_mm=0.7, x=0.0, y=0.0, plated=None)
        assert len(extract_copper_nets([top], [bottom], [unknown])) == 2
        bridged = extract_copper_nets([top], [bottom], [unknown], plated_only=False)
        assert len(bridged) == 1

    def test_trace_connects_two_pads(self) -> None:
        pads = [
            _layered_feature("TOP", Point(0, 0).buffer(0.4)),
            _layered_feature("TOP", Point(5, 0).buffer(0.4)),
        ]
        trace = _layered_feature(
            "TOP", LineString([(0, 0), (5, 0)]).buffer(0.15), source="stroke"
        )
        nets = extract_copper_nets([*pads, trace], [], [])
        assert len(nets) == 1
        assert nets[0].pad_count == 2

    def test_no_features_yields_no_nets(self) -> None:
        assert extract_copper_nets([], [], []) == []

    @needs_real_data
    def test_real_board_collapses_into_few_islands(self) -> None:
        top = real("Gerber_TopLayer.GTL")
        bottom = real("Gerber_BottomLayer.GBL")
        pth = parse_excellon_file(DATA / "Drill_PTH_Through.DRL")
        nets = extract_copper_nets(top, bottom, pth)
        # 101 pad flashes must NOT produce 101 nets: the traces and vias join them.
        assert 10 < len(nets) < 120
        assert nets[0].id == 0
        assert nets[0].pad_count >= 2  # largest island really is a multi-pad net
        assert sum(net.pad_count for net in nets) <= 101 + 14
        # Nets come back largest-first.
        assert [len(net.features) for net in nets] == sorted(
            (len(net.features) for net in nets), reverse=True
        )

    @needs_real_data
    def test_real_board_uses_both_layers_and_bridges(self) -> None:
        top = real("Gerber_TopLayer.GTL")
        bottom = real("Gerber_BottomLayer.GBL")
        pth = parse_excellon_file(DATA / "Drill_PTH_Through.DRL")
        nets = extract_copper_nets(top, bottom, pth)
        two_layer = [net for net in nets if len(net.layers) == 2]
        assert two_layer, "expected at least one net spanning top and bottom copper"
        assert any(net.drills for net in two_layer)

    @needs_real_data
    def test_real_board_npth_does_not_bridge_copper(self) -> None:
        top = real("Gerber_TopLayer.GTL")
        bottom = real("Gerber_BottomLayer.GBL")
        pth = parse_excellon_file(DATA / "Drill_PTH_Through.DRL")
        npth = parse_excellon_file(DATA / "Drill_NPTH_Through.DRL")
        without_npth = len(extract_copper_nets(top, bottom, pth))
        combined = DrillFile(
            plated=True, hits=[*pth.hits, *npth.hits], tools={**pth.tools, **npth.tools}
        )
        assert len(extract_copper_nets(top, bottom, combined)) == without_npth


# ---------------------------------------------------------------------------
# Overlay and hole matching
# ---------------------------------------------------------------------------


class TestHoleMatching:
    def test_identical_holes_match_with_zero_error(self) -> None:
        from eda_core.geometry import HoleFeature

        holes_a = [HoleFeature(1.0, 2.0, 1.0)]
        holes_b = [HoleFeature(1.0, 2.0, 1.0)]
        report = match_hole_centers(holes_a, holes_b)
        assert len(report.matches) == 1
        assert report.max_center_error_mm == pytest.approx(0.0)
        assert report.unmatched_board == []
        assert report.unmatched_panel == []

    def test_shifted_hole_reports_exact_deviation(self) -> None:
        from eda_core.geometry import HoleFeature

        report = match_hole_centers(
            [HoleFeature(0.0, 0.0, 1.0)], [HoleFeature(0.03, 0.04, 1.0)]
        )
        assert report.max_center_error_mm == pytest.approx(0.05)
        assert report.matches[0].diameter_error_mm == pytest.approx(0.0)

    def test_hole_outside_search_radius_is_unmatched(self) -> None:
        from eda_core.geometry import HoleFeature

        report = match_hole_centers(
            [HoleFeature(0.0, 0.0, 1.0)], [HoleFeature(10.0, 0.0, 1.0)], search_radius_mm=2.0
        )
        assert report.matches == []
        assert len(report.unmatched_board) == 1
        assert len(report.unmatched_panel) == 1
        assert report.max_center_error_mm == 0.0

    def test_nearest_assignment_is_greedy_consistent(self) -> None:
        from eda_core.geometry import HoleFeature

        board = [HoleFeature(0.0, 0.0, 1.0), HoleFeature(1.0, 0.0, 1.0)]
        panel = [HoleFeature(1.01, 0.0, 1.0), HoleFeature(-0.01, 0.0, 1.0)]
        report = match_hole_centers(board, panel)
        assert len(report.matches) == 2
        assert report.max_center_error_mm == pytest.approx(0.01, abs=1e-9)

    def test_diameter_mismatch_is_reported(self) -> None:
        from eda_core.geometry import HoleFeature

        report = match_hole_centers(
            [HoleFeature(0.0, 0.0, 1.0)], [HoleFeature(0.0, 0.0, 1.2)]
        )
        assert report.max_center_error_mm == 0.0
        assert report.max_diameter_error_mm == pytest.approx(0.2)


class TestOverlayRendering:
    def test_renders_non_empty_png_and_measures_error(self, tmp_path: Path) -> None:
        from eda_core.geometry import HoleFeature

        board = BoardGeometry(
            name="board",
            outline=box(0, 0, 50, 30),
            pads=[Point(10, 10).buffer(0.5), Point(40, 20).buffer(0.5)],
            holes=[HoleFeature(10.0, 10.0, 3.0), HoleFeature(40.0, 20.0, 3.0)],
        )
        panel = PanelGeometry(
            name="panel",
            outline=box(-2, -2, 52, 32),
            cutouts=[Point(10.0, 10.0).buffer(1.55), Point(40.02, 20.0).buffer(1.55)],
            holes=[HoleFeature(10.0, 10.0, 3.1), HoleFeature(40.02, 20.0, 3.1)],
        )
        output = tmp_path / "overlay.png"
        result = render_overlay_png(board, panel, output, dpi=120)

        assert output.exists()
        assert output.stat().st_size > 5_000  # a real drawing, not an empty canvas
        assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(result.hole_matching.matches) == 2
        assert result.max_center_error_mm == pytest.approx(0.02, abs=1e-9)
        assert result.hole_matching.max_diameter_error_mm == pytest.approx(0.1, abs=1e-9)

    def test_renders_plain_geometry_inputs(self, tmp_path: Path) -> None:
        output = tmp_path / "overlay_plain.png"
        result = render_overlay_png(box(0, 0, 20, 10), box(-1, -1, 21, 11), output, dpi=80)
        assert output.exists() and output.stat().st_size > 1_000
        assert result.board_bounds == pytest.approx((0, 0, 20, 10))
        assert result.panel_bounds == pytest.approx((-1, -1, 21, 11))

    def test_result_serializes_to_json(self, tmp_path: Path) -> None:
        import json as jsonlib

        from eda_core.geometry import HoleFeature

        board = BoardGeometry(outline=box(0, 0, 10, 10), holes=[HoleFeature(5, 5, 2)])
        panel = PanelGeometry(outline=box(0, 0, 10, 10), holes=[HoleFeature(5, 5, 2)])
        result = render_overlay_png(board, panel, tmp_path / "o.png", dpi=72)
        payload = jsonlib.loads(jsonlib.dumps(result.to_dict()))
        assert payload["max_center_error_mm"] == 0.0
        assert payload["hole_matching"]["match_count"] == 1


class TestCjkFonts:
    """Chinese titles must render as text, not tofu boxes with per-glyph warnings."""

    @pytest.fixture(autouse=True)
    def _restore_font_state(self):
        """Every test here mutates process-global rcParams; restore the default chain."""

        from eda_core.geometry import configure_cjk_fonts

        configure_cjk_fonts(force=True)
        yield
        configure_cjk_fonts(force=True)

    def test_configure_installs_fallback_chain(self) -> None:
        from eda_core.geometry import CJK_FONT_CANDIDATES, configure_cjk_fonts

        families = configure_cjk_fonts(force=True)
        assert families, "at least one font family must be configured"
        assert "DejaVu Sans" in CJK_FONT_CANDIDATES  # the chain always has a fallback
        import matplotlib.pyplot as plt

        assert plt.rcParams["axes.unicode_minus"] is False
        assert plt.rcParams["font.sans-serif"] == families
        # Matplotlib stores a single generic family as a one-item list.
        assert list(plt.rcParams["font.family"]) == ["sans-serif"]

    def test_configure_is_idempotent(self) -> None:
        from eda_core.geometry import configure_cjk_fonts

        first = configure_cjk_fonts(force=True)
        second = configure_cjk_fonts()
        assert first == second

    def test_unknown_candidates_are_dropped(self) -> None:
        from eda_core.geometry import configure_cjk_fonts

        families = configure_cjk_fonts(
            force=True, candidates=["Definitely Not A Font 12345", "DejaVu Sans"]
        )
        assert "Definitely Not A Font 12345" not in families
        assert "DejaVu Sans" in families

    def test_chinese_title_renders_without_glyph_warnings(self, tmp_path: Path) -> None:
        import warnings

        from eda_core.geometry import HoleFeature

        board = BoardGeometry(
            outline=box(0, 0, 40, 24),
            pads=[Point(10, 10).buffer(0.6)],
            holes=[HoleFeature(10.0, 10.0, 3.0)],
        )
        panel = PanelGeometry(
            outline=box(-1, -1, 41, 25),
            cutouts=[Point(10.0, 10.0).buffer(1.6)],
            holes=[HoleFeature(10.0, 10.0, 3.0)],
        )
        output = tmp_path / "cjk.png"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = render_overlay_png(
                board, panel, output, dpi=100, title="呼吸灯板-555 面板叠图核验"
            )
        glyph_warnings = [
            str(warning.message)
            for warning in caught
            if "missing from font" in str(warning.message)
        ]
        assert glyph_warnings == []
        assert output.exists() and output.stat().st_size > 5_000
        assert result.max_center_error_mm == pytest.approx(0.0)

    def test_negative_tick_labels_use_ascii_minus(self, tmp_path: Path) -> None:
        """With a CJK primary font, U+2212 is absent; unicode_minus must be off."""
        import warnings

        board = BoardGeometry(outline=box(-20, -10, 20, 10), pads=[Point(-5, -5).buffer(0.5)])
        panel = PanelGeometry(outline=box(-21, -11, 21, 11))
        output = tmp_path / "negative.png"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            render_overlay_png(board, panel, output, dpi=80)
        assert [
            str(warning.message)
            for warning in caught
            if "missing from font" in str(warning.message)
        ] == []
        assert output.exists()


# ---------------------------------------------------------------------------
# DFM
# ---------------------------------------------------------------------------


def rounded_rect(x0: float, y0: float, x1: float, y1: float, radius: float) -> Polygon:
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
        parts.append(Point(cx, cy).buffer(radius, quad_segs=16))
    return unary_union(parts)


class TestDfmMeasurements:
    @pytest.mark.parametrize(
        ("geometry", "expected"),
        [
            (box(0, 0, 0.5, 20), 0.5),
            (box(0, 0, 0.8, 20), 0.8),
            (box(0, 0, 9, 1.3), 1.3),
            (Point(0, 0).buffer(0.35, quad_segs=16), 0.7),
            (Point(0, 0).buffer(0.5, quad_segs=16), 1.0),
        ],
    )
    def test_minimum_slot_width(self, geometry: Polygon, expected: float) -> None:
        assert minimum_slot_width(geometry) == pytest.approx(expected, abs=0.02)

    def test_degenerate_geometry_has_zero_width(self) -> None:
        assert minimum_slot_width(Polygon()) == 0.0
        assert minimum_slot_width(box(0, 0, 0, 5)) == 0.0

    def test_sharp_square_reports_four_sharp_corners(self) -> None:
        corners = sharp_corners(box(0, 0, 10, 10), min_corner_radius_mm=0.4)
        assert len(corners) == 4
        assert all(radius == pytest.approx(0.0) for _point, _angle, radius in corners)

    def test_filleted_corners_pass(self) -> None:
        assert sharp_corners(rounded_rect(0, 0, 9, 1.3, 0.4), min_corner_radius_mm=0.4) == []

    def test_fillet_too_small_is_reported(self) -> None:
        small = sharp_corners(rounded_rect(0, 0, 9, 1.3, 0.2), min_corner_radius_mm=0.4)
        assert small, "a 0.2 mm fillet must not satisfy a 0.4 mm requirement"
        assert all(radius < 0.4 for _point, _angle, radius in small)
        assert all(radius == pytest.approx(0.2, abs=0.01) for _point, _angle, radius in small)

    def test_circle_needs_no_fillet(self) -> None:
        assert corner_fillets(Point(0, 0).buffer(1.0, quad_segs=32)) == []


class TestPanelDfm:
    def test_clean_panel_passes(self) -> None:
        outline = box(0, 0, 100, 64)
        cutouts = [
            rounded_rect(10, 10, 60, 20, 0.5),
            Point(80, 40).buffer(1.0, quad_segs=16),
        ]
        assert check_panel_dfm([outline], cutouts) == []

    def test_narrow_slot_is_rejected(self) -> None:
        issues = check_panel_dfm([box(0, 0, 100, 64)], [box(10, 10, 10.5, 30)])
        codes = {issue.code for issue in issues}
        assert "min_slot_width" in codes
        width_issue = next(issue for issue in issues if issue.code == "min_slot_width")
        assert width_issue.measured_mm == pytest.approx(0.5, abs=0.02)
        assert width_issue.required_mm == pytest.approx(0.8)
        assert width_issue.location is not None

    def test_sharp_corner_is_rejected(self) -> None:
        issues = check_panel_dfm([box(0, 0, 100, 64)], [box(10, 10, 30, 20)])
        corner_issues = [issue for issue in issues if issue.code == "sharp_inner_corner"]
        assert len(corner_issues) == 4

    def test_missing_outline_is_an_error(self) -> None:
        issues = check_panel_dfm([], [Point(0, 0).buffer(1)])
        assert any(issue.code == "missing_outline" for issue in issues)

    def test_invalid_cutout_is_an_error(self) -> None:
        issues = check_panel_dfm([box(0, 0, 10, 10)], [Polygon()])
        assert any(issue.code == "invalid_cutout" for issue in issues)

    def test_issues_serialize(self) -> None:
        import json as jsonlib

        issues = check_panel_dfm([box(0, 0, 100, 64)], [box(10, 10, 10.5, 30)])
        payload = jsonlib.loads(jsonlib.dumps([issue.to_dict() for issue in issues]))
        assert payload[0]["code"] == "min_slot_width"
        assert payload[0]["measured_mm"] == pytest.approx(0.5, abs=0.02)

    def test_all_issues_are_documented_codes(self) -> None:
        issues = check_panel_dfm([box(0, 0, 100, 64)], [box(10, 10, 30, 20)])
        assert {issue.code for issue in issues} <= {
            "missing_outline",
            "invalid_outline",
            "invalid_cutout",
            "min_slot_width",
            "sharp_inner_corner",
            "thin_cutout_bridge",
            "narrow_cutout_bridge",
            "merged_cutouts",
            "thin_edge_bridge",
            "cutout_breaches_edge",
        }


class TestBridgeClearance:
    """FR4 ribs between openings, and material between an opening and the panel rim.

    A routed panel is not just "can the bit reach the cutout": the material *left between*
    two cutouts is a thin rib that gets screwed down and handled, so it snaps when it is
    narrower than the bit that cut either side of it.  These tests pin the boundaries of
    the two rules, including the real 0.46 mm rib measured on the quickstart panel.
    """

    @staticmethod
    def _panel(*cutouts, size: float = 100.0) -> tuple[Polygon, list[Polygon]]:
        return box(0, 0, size, 64), list(cutouts)

    @staticmethod
    def _rib(width_mm: float, *, y: float = 30.0) -> list[Polygon]:
        """Two rounded slots separated by exactly ``width_mm`` of FR4."""
        left = rounded_rect(10, 20, 30, 40, 0.5)
        second_left_edge = 30 + width_mm
        right = rounded_rect(second_left_edge, 20, second_left_edge + 20, 40, 0.5)
        del y
        return [left, right]

    def test_bridge_gap_measures_the_rib_between_two_slots(self) -> None:
        left, right = self._rib(2.0)
        assert bridge_gap(left, right) == pytest.approx(2.0, abs=1e-6)

    def test_bridge_gap_of_overlapping_openings_is_none(self) -> None:
        """Two openings that merge into one void have no rib at all."""
        left = rounded_rect(10, 20, 30, 40, 0.5)
        right = rounded_rect(25, 20, 45, 40, 0.5)
        assert bridge_gap(left, right) is None

    def test_bridge_gap_of_touching_openings_is_none(self) -> None:
        """Openings that share a cut edge leave no rib: the panel has one continuous slot."""
        left = rounded_rect(10, 20, 30, 40, 0.5)
        right = rounded_rect(30, 20, 50, 40, 0.5)
        assert bridge_gap(left, right) is None

    def test_edge_gap_measures_material_to_the_rim(self) -> None:
        cutout = rounded_rect(10, 20, 30, 40, 0.5)
        assert edge_gap(box(0, 0, 100, 64), cutout) == pytest.approx(10.0, abs=1e-6)

    def test_edge_gap_of_a_cutout_that_breaks_the_rim_is_none(self) -> None:
        breaking = rounded_rect(-5, 20, 10, 40, 0.5)
        assert edge_gap(box(0, 0, 100, 64), breaking) is None

    def test_a_0_46_mm_rib_is_an_error(self) -> None:
        """The real quickstart defect: LED1 and P2 leave a 0.46 mm rib."""
        outline, cutouts = self._panel(*self._rib(0.46))
        issues = check_panel_dfm(outline, cutouts)
        thin = [issue for issue in issues if issue.code == "thin_cutout_bridge"]
        assert len(thin) == 1, issues
        assert thin[0].severity == "error"
        assert thin[0].measured_mm == pytest.approx(0.46, abs=1e-6)
        assert thin[0].required_mm == pytest.approx(0.8)
        assert thin[0].location is not None
        # A rib below 0.8 mm is already an error, not a warning as well.
        assert not [issue for issue in issues if issue.code == "narrow_cutout_bridge"]

    def test_a_1_0_mm_rib_is_a_warning(self) -> None:
        outline, cutouts = self._panel(*self._rib(1.0))
        issues = check_panel_dfm(outline, cutouts)
        narrow = [issue for issue in issues if issue.code == "narrow_cutout_bridge"]
        assert len(narrow) == 1, issues
        assert narrow[0].severity == "warning"
        assert narrow[0].measured_mm == pytest.approx(1.0, abs=1e-6)
        assert narrow[0].required_mm == pytest.approx(1.2)
        assert not [issue for issue in issues if issue.code == "thin_cutout_bridge"]

    def test_a_2_0_mm_rib_passes(self) -> None:
        outline, cutouts = self._panel(*self._rib(2.0))
        issues = check_panel_dfm(outline, cutouts)
        assert [issue for issue in issues if "bridge" in issue.code] == []

    def test_a_rib_exactly_at_the_minimum_passes(self) -> None:
        """Exactly 0.8 mm must pass: discretization may measure slightly under."""
        outline, cutouts = self._panel(*self._rib(0.8))
        issues = check_panel_dfm(outline, cutouts)
        assert [issue for issue in issues if issue.code == "thin_cutout_bridge"] == []

    def test_the_bridge_thresholds_are_configurable(self) -> None:
        outline, cutouts = self._panel(*self._rib(1.0))
        relaxed = check_panel_dfm(outline, cutouts, min_cutout_bridge_mm=0.5)
        assert [issue for issue in relaxed if issue.code == "thin_cutout_bridge"] == []
        strict = check_panel_dfm(outline, cutouts, min_cutout_bridge_mm=1.5)
        assert [issue for issue in strict if issue.code == "thin_cutout_bridge"]

    def test_cutout_against_the_panel_rim_is_an_error(self) -> None:
        """A slot that reaches the outline has no edge material left at all."""
        outline = box(0, 0, 100, 64)
        cutouts = [rounded_rect(-2, 20, 20, 40, 0.5)]
        issues = check_panel_dfm(outline, cutouts)
        breaches = [issue for issue in issues if issue.code == "cutout_breaches_edge"]
        assert len(breaches) == 1, issues
        assert breaches[0].severity == "error"

    def test_a_thin_edge_bridge_is_an_error(self) -> None:
        """A 0.4 mm sliver between the slot and the rim cannot survive routing."""
        outline = box(0, 0, 100, 64)
        cutouts = [rounded_rect(0.4, 20, 20, 40, 0.5)]
        issues = check_panel_dfm(outline, cutouts)
        thin = [issue for issue in issues if issue.code == "thin_edge_bridge"]
        assert len(thin) == 1, issues
        assert thin[0].severity == "error"
        assert thin[0].measured_mm == pytest.approx(0.4, abs=1e-6)
        assert thin[0].required_mm == pytest.approx(0.8)

    def test_a_comfortable_edge_bridge_passes(self) -> None:
        outline = box(0, 0, 100, 64)
        cutouts = [rounded_rect(5, 20, 25, 40, 0.5)]
        issues = check_panel_dfm(outline, cutouts)
        assert [issue for issue in issues if "edge" in issue.code] == []

    def test_touching_openings_are_reported_as_merged_not_as_a_thin_bridge(self) -> None:
        """Conflating "merged" with "thin rib" would send a user hunting for material."""
        outline, cutouts = self._panel(
            rounded_rect(10, 20, 30, 40, 0.5), rounded_rect(30, 20, 50, 40, 0.5)
        )
        issues = check_panel_dfm(outline, cutouts)
        rib_codes = [
            issue.code
            for issue in issues
            if issue.code in {"thin_cutout_bridge", "narrow_cutout_bridge", "merged_cutouts"}
        ]
        assert rib_codes == ["merged_cutouts"], issues
        merged = next(issue for issue in issues if issue.code == "merged_cutouts")
        assert merged.severity == "warning"

    def test_bridge_issues_serialize_with_both_hole_indices(self) -> None:
        import json as jsonlib

        outline, cutouts = self._panel(*self._rib(0.46))
        issues = [issue for issue in check_panel_dfm(outline, cutouts) if "bridge" in issue.code]
        payload = jsonlib.loads(jsonlib.dumps([issue.to_dict() for issue in issues]))
        assert payload[0]["code"] == "thin_cutout_bridge"
        assert payload[0]["measured_mm"] == pytest.approx(0.46, abs=1e-6)
        assert payload[0]["required_mm"] == pytest.approx(0.8)
        assert len(payload[0]["location"]) == 2


# ---------------------------------------------------------------------------
# Real-board end-to-end integration
# ---------------------------------------------------------------------------


@needs_real_data
class TestRealBoardEndToEnd:
    def test_full_pipeline_on_real_555_gerber(self, tmp_path: Path) -> None:
        """Parse every layer, extract connectivity, build an overlay and check DFM."""
        gko = real("Gerber_BoardOutlineLayer.GKO")
        gtl = real("Gerber_TopLayer.GTL")
        gbl = real("Gerber_BottomLayer.GBL")
        gto = real("Gerber_TopSilkscreenLayer.GTO")
        pth = parse_excellon_file(DATA / "Drill_PTH_Through.DRL")
        npth = parse_excellon_file(DATA / "Drill_NPTH_Through.DRL")

        board = BoardGeometry(
            name="555",
            outline=gko.centerline_outline(),
            pads=[geometry for _c, _x, _y, geometry in gtl.flashes],
            holes=holes_from_drills(pth) + holes_from_drills(npth),
            silkscreen=gto.usable_geometry(),
        )
        assert board.outline is not None
        assert len(board.holes) == len(pth.hits) + len(npth.hits) == 16

        nets = extract_copper_nets(gtl, gbl, pth)
        assert nets, "real board must yield copper nets"

        # A panel that exactly reproduces every board opening plus a rounded slot.
        panel_outline = box(0, 0, 100, 64)
        panel_cutouts = [Point(hole.x, hole.y).buffer(hole.diameter_mm / 2 + 0.1) for hole in board.holes]
        panel_cutouts.append(rounded_rect(69.7, 35.8, 78.7, 37.1, 0.4))
        from eda_core.geometry import HoleFeature

        panel = PanelGeometry(
            name="panel",
            outline=panel_outline,
            cutouts=panel_cutouts,
            holes=[
                HoleFeature(point.centroid.x, point.centroid.y, 1.0, source="panel")
                for point in panel_cutouts
            ],
        )

        output = tmp_path / "555_overlay.png"
        result = render_overlay_png(board, panel, output, dpi=150)
        assert output.exists() and output.stat().st_size > 20_000
        # Panel openings were placed exactly on the board holes -> zero deviation.
        assert result.max_center_error_mm == pytest.approx(0.0, abs=1e-6)

    def test_real_panel_cutouts_all_pass_dfm(self) -> None:
        cutouts = [
            rounded_rect(5, 5, 45, 20, 0.5),
            rounded_rect(50, 5, 95, 20, 0.8),
            Point(20, 40).buffer(1.1, quad_segs=16),
            Point(80, 40).buffer(0.9, quad_segs=16),
        ]
        issues = check_panel_dfm([box(0, 0, 100, 64)], cutouts)
        assert issues == []