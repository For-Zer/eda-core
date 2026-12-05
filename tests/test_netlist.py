"""Unit tests for the canonical netlist model, JLCEDA parser, and F1 comparator.

Five required scenarios live in :class:`TestRequiredScenarios`:

1. identical netlists            -> F1 = 1.0
2. renamed nets, same connectivity -> F1 = 1.0 (name-agnostic)
3. one wire cut                  -> recall/precision drop, exactly one missing connection
4. two nets shorted together     -> extra connections, F1 < 1
5. a resistor value changed      -> component diff, connectivity still F1 = 1.0

The real 555 project netlist captured from JLCEDA Pro 4.1.126 backs the parser and
round-trip tests (``tests/data/netlist_555_page0.json``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eda_core.netlist import (
    ComponentInfo,
    NetlistModelError,
    NetlistParseError,
    NetlistGraph,
    PinRef,
    compare_pin_net_pairs,
    connectivity_f1,
    is_topologically_equivalent,
    net_alignment,
    normalize_designator,
    normalize_net_name,
    normalize_pin,
    parse_jlceda_netlist,
)

DATA = Path(__file__).parent / "data"
REAL_NETLIST = DATA / "netlist_555_page0.json"


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def make_graph(
    components: dict[str, list[str]],
    nets: dict[str, list[tuple[str, str]]],
    values: dict[str, str] | None = None,
) -> NetlistGraph:
    """Build a graph from ``{designator: [pins]}`` and ``{net: [(ref, pin)]}``."""
    values = values or {}
    comp_infos = {
        designator: ComponentInfo(
            designator=designator,
            name=designator,
            value=values.get(designator),
            pins={pin: f"pin{pin}" for pin in pins},
        )
        for designator, pins in components.items()
    }
    pin_to_net = {
        PinRef(designator, pin): net for net, pins in nets.items() for designator, pin in pins
    }
    return NetlistGraph.build(comp_infos, pin_to_net)


def divider_board() -> NetlistGraph:
    """A tiny but realistic two-resistor divider with a decoupling cap.

    R1.1 -- VIN -- R2.1 ; R1.2 -- MID -- R2.2 ; C1 across VIN/MID ; a 3-pin connector
    and a ground net that ties three pins together.
    """
    components = {
        "R1": ["1", "2"],
        "R2": ["1", "2"],
        "C1": ["1", "2"],
        "J1": ["1", "2", "3"],
        "U1": ["1", "2"],
    }
    nets = {
        "VIN": [("R1", "1"), ("R2", "1"), ("C1", "1"), ("J1", "1")],
        "MID": [("R1", "2"), ("R2", "2"), ("C1", "2"), ("U1", "1")],
        "GND": [("J1", "2"), ("J1", "3"), ("U1", "2")],
    }
    values = {"R1": "1k", "R2": "2k", "C1": "100nF"}
    return make_graph(components, nets, values)


# ---------------------------------------------------------------------------
# Normalization / model
# ---------------------------------------------------------------------------


class TestNormalization:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("gnd", "GND"),
            ("  Gnd  ", "GND"),
            ("VBUS  in", "VBUS IN"),
            ("\tVbus\tIn\n", "VBUS IN"),
            ("", ""),
            (None, ""),
        ],
    )
    def test_net_name_normalization(self, raw: str | None, expected: str) -> None:
        assert normalize_net_name(raw) == expected

    def test_designator_normalization(self) -> None:
        assert normalize_designator(" r12 ") == "R12"
        assert normalize_pin(" A1B12 ") == "A1B12"  # pin case is significant

    def test_pinref_requires_both_parts(self) -> None:
        with pytest.raises(NetlistModelError):
            PinRef("R1", "")
        with pytest.raises(NetlistModelError):
            PinRef("", "1")

    def test_pinref_parse(self) -> None:
        assert PinRef.parse("R1.2") == PinRef("R1", "2")
        assert PinRef.parse("U1:A1B12") == PinRef("U1", "A1B12")
        assert PinRef.parse(" J1/3 ") == PinRef("J1", "3")
        with pytest.raises(NetlistModelError):
            PinRef.parse("nonsense")

    def test_pinref_ordering_is_stable(self) -> None:
        pins = [PinRef("R2", "2"), PinRef("R1", "1"), PinRef("R1", "2")]
        assert sorted(pins) == [PinRef("R1", "1"), PinRef("R1", "2"), PinRef("R2", "2")]


class TestNetlistGraph:
    def test_build_groups_pins_by_net_and_drops_blanks(self) -> None:
        graph = NetlistGraph.build(
            {"R1": ComponentInfo("R1", "R", pins={"1": "a", "2": "b"})},
            {PinRef("R1", "1"): "  vin ", PinRef("R1", "2"): "   "},
        )
        assert graph.nets == {"VIN": frozenset({PinRef("R1", "1")})}
        assert graph.pins() == frozenset({PinRef("R1", "1")})
        assert graph.isolated_pins() == frozenset({PinRef("R1", "2")})

    def test_validate_detects_view_mismatch(self) -> None:
        graph = NetlistGraph(components={}, nets={}, pin_to_net={})
        graph.nets = {"GND": frozenset({PinRef("R1", "1")})}  # deliberately out of sync
        with pytest.raises(NetlistModelError):
            graph.validate()

    def test_validate_detects_unknown_component(self) -> None:
        graph = NetlistGraph(components={}, nets={}, pin_to_net={PinRef("X9", "1"): "GND"})
        with pytest.raises(NetlistModelError):
            graph.validate()

    def test_value_and_metadata_roundtrip(self) -> None:
        graph = divider_board()
        payload = graph.to_dict()
        assert payload["components"]["R1"]["value"] == "1k"
        assert set(payload["nets"]) == {"VIN", "MID", "GND"}
        assert payload["metadata"] == {}

    def test_net_sizes_histogram(self) -> None:
        # VIN=4 pins -> 1 net, MID=4 pins -> 1 net, GND=3 pins -> 1 net
        assert divider_board().net_sizes() == {3: 1, 4: 2}


# ---------------------------------------------------------------------------
# Required five scenarios
# ---------------------------------------------------------------------------


class TestRequiredScenarios:
    def test_01_identical_netlists_score_perfect_f1(self) -> None:
        a = divider_board()
        b = divider_board()
        report = compare_pin_net_pairs(a, b)
        assert report.f1 == 1.0
        assert report.precision == 1.0
        assert report.recall == 1.0
        assert report.missing_connections == []
        assert report.extra_connections == []
        assert report.component_diffs == []
        assert report.matched_nets == report.truth_net_count == 3
        assert report.comparable_net_count == 3
        assert report.exact

    def test_02_renamed_nets_keep_f1_at_one(self) -> None:
        """Renaming every net (or a student re-labelling) must not cost connectivity."""
        renamed = make_graph(
            {"R1": ["1", "2"], "R2": ["1", "2"], "C1": ["1", "2"], "J1": ["1", "2", "3"], "U1": ["1", "2"]},
            {
                "NET_A": [("R1", "1"), ("R2", "1"), ("C1", "1"), ("J1", "1")],
                "  net_b ": [("R1", "2"), ("R2", "2"), ("C1", "2"), ("U1", "1")],
                "ground": [("J1", "2"), ("J1", "3"), ("U1", "2")],
            },
            {"R1": "1k", "R2": "2k", "C1": "100nF"},
        )
        report = compare_pin_net_pairs(renamed, divider_board())
        assert report.f1 == 1.0
        assert report.precision == 1.0
        assert report.recall == 1.0
        assert report.missing_connections == []
        assert report.extra_connections == []
        assert is_topologically_equivalent(renamed, divider_board())
        # Net alignment still surfaces the renaming as an explanation.
        aligned = {pair[0]: pair[1] for pair in net_alignment(renamed, divider_board())}
        assert aligned["NET_A"] == "VIN"
        assert all(overlap == 1.0 for _, _, overlap in report.net_pairs)

    def test_03_broken_wire_costs_recall(self) -> None:
        """Cutting C1 away from VIN loses exactly the pairs that involved C1.1."""
        broken = make_graph(
            {"R1": ["1", "2"], "R2": ["1", "2"], "C1": ["1", "2"], "J1": ["1", "2", "3"], "U1": ["1", "2"]},
            {
                "VIN": [("R1", "1"), ("R2", "1"), ("J1", "1")],
                "VIN_ORPHAN": [("C1", "1")],
                "MID": [("R1", "2"), ("R2", "2"), ("C1", "2"), ("U1", "1")],
                "GND": [("J1", "2"), ("J1", "3"), ("U1", "2")],
            },
            {"R1": "1k", "R2": "2k", "C1": "100nF"},
        )
        truth = divider_board()
        report = compare_pin_net_pairs(broken, truth)

        assert report.f1 < 1.0
        assert report.recall < 1.0
        assert report.precision == 1.0  # no invented connectivity
        assert len(report.missing_connections) == 3
        missing = {frozenset((c.a, c.b)) for c in report.missing_connections}
        assert missing == {
            frozenset((PinRef("C1", "1"), PinRef("R1", "1"))),
            frozenset((PinRef("C1", "1"), PinRef("R2", "1"))),
            frozenset((PinRef("C1", "1"), PinRef("J1", "1"))),
        }
        assert report.extra_connections == []
        assert not is_topologically_equivalent(broken, truth)
        # truth pairs: VIN 4 pins -> 6, MID 4 -> 6, GND 3 -> 3, total 15.
        # broken pairs: VIN 3 -> 3, MID 4 -> 6, GND 3 -> 3, total 12; all 12 still match.
        assert report.truth_connection_count == 15
        assert report.matched_connections == 12
        assert report.recall == pytest.approx(12 / 15)

    def test_04_shorting_two_nets_costs_precision(self) -> None:
        shorted = make_graph(
            {"R1": ["1", "2"], "R2": ["1", "2"], "C1": ["1", "2"], "J1": ["1", "2", "3"], "U1": ["1", "2"]},
            {
                # VIN and MID merged into one conductor by a solder bridge.
                "VIN": [
                    ("R1", "1"),
                    ("R2", "1"),
                    ("C1", "1"),
                    ("J1", "1"),
                    ("R1", "2"),
                    ("R2", "2"),
                    ("C1", "2"),
                    ("U1", "1"),
                ],
                "GND": [("J1", "2"), ("J1", "3"), ("U1", "2")],
            },
            {"R1": "1k", "R2": "2k", "C1": "100nF"},
        )
        truth = divider_board()
        report = compare_pin_net_pairs(shorted, truth)

        assert report.f1 < 1.0
        assert report.precision < 1.0
        assert report.recall == 1.0  # every real connection is still present
        assert report.missing_connections == []
        assert len(report.extra_connections) == 16  # 4x4 cross pairs between VIN and MID
        assert all(
            (c.a.designator in {"R1", "R2", "C1", "J1", "U1"}) for c in report.extra_connections
        )
        # The 16 extra pairs are exactly the VIN-pins x MID-pins product.
        vin = {PinRef("R1", "1"), PinRef("R2", "1"), PinRef("C1", "1"), PinRef("J1", "1")}
        mid = {PinRef("R1", "2"), PinRef("R2", "2"), PinRef("C1", "2"), PinRef("U1", "1")}
        expected = {frozenset((a, b)) for a in vin for b in mid}
        assert {frozenset((c.a, c.b)) for c in report.extra_connections} == expected
        assert report.predicted_connection_count == 31  # 15 true + 16 spurious
        assert not is_topologically_equivalent(shorted, truth)

    def test_05_value_change_is_a_component_diff_not_a_connectivity_loss(self) -> None:
        changed = make_graph(
            {"R1": ["1", "2"], "R2": ["1", "2"], "C1": ["1", "2"], "J1": ["1", "2", "3"], "U1": ["1", "2"]},
            {
                "VIN": [("R1", "1"), ("R2", "1"), ("C1", "1"), ("J1", "1")],
                "MID": [("R1", "2"), ("R2", "2"), ("C1", "2"), ("U1", "1")],
                "GND": [("J1", "2"), ("J1", "3"), ("U1", "2")],
            },
            {"R1": "10k", "R2": "2k", "C1": "100nF"},  # R1 tampered: 1k -> 10k
        )
        truth = divider_board()
        report = compare_pin_net_pairs(changed, truth)

        assert report.f1 == 1.0  # topology untouched
        assert report.missing_connections == []
        assert report.extra_connections == []
        value_diffs = [d for d in report.component_diffs if d.kind == "value"]
        assert len(value_diffs) == 1
        assert value_diffs[0].designator == "R1"
        assert value_diffs[0].predicted == "10k"
        assert value_diffs[0].truth == "1k"
        # Connectivity-only equivalence is still True: the F1 metric is deliberate.
        assert is_topologically_equivalent(changed, truth)
        assert report.exact  # exact == no connection loss; value drift is reported separately


# ---------------------------------------------------------------------------
# Additional comparator behaviour
# ---------------------------------------------------------------------------


class TestComparatorEdgeCases:
    def test_both_empty_is_perfect_by_convention(self) -> None:
        empty = NetlistGraph()
        report = compare_pin_net_pairs(empty, NetlistGraph())
        assert report.f1 == 1.0
        assert report.precision == 1.0
        assert report.recall == 1.0
        assert is_topologically_equivalent(empty, NetlistGraph())

    def test_single_pin_nets_contribute_no_pairs(self) -> None:
        a = make_graph({"R1": ["1"], "R2": ["2"]}, {"A": [("R1", "1")], "B": [("R2", "2")]})
        b = make_graph({"R1": ["1"], "R2": ["2"]}, {"X": [("R1", "1")]})
        report = compare_pin_net_pairs(a, b)
        # No net has >= 2 pins, so the pair universe is empty on both sides.
        assert report.f1 == 1.0
        assert report.predicted_connection_count == 0

    def test_missing_and_extra_components(self) -> None:
        pred = make_graph({"R1": ["1", "2"], "R9": ["1"]}, {"N": [("R1", "1"), ("R1", "2")]})
        truth = make_graph({"R1": ["1", "2"], "R2": ["1"]}, {"N": [("R1", "1"), ("R1", "2")]})
        report = compare_pin_net_pairs(pred, truth)
        kinds = {(d.designator, d.kind) for d in report.component_diffs}
        assert ("R9", "extra") in kinds
        assert ("R2", "missing") in kinds

    def test_pin_set_change_is_reported(self) -> None:
        pred = make_graph({"U1": ["1", "2", "3"]}, {"N": [("U1", "1"), ("U1", "2")]})
        truth = make_graph({"U1": ["1", "2"]}, {"N": [("U1", "1"), ("U1", "2")]})
        report = compare_pin_net_pairs(pred, truth)
        assert any(d.kind == "pins" and d.designator == "U1" for d in report.component_diffs)

    def test_attribute_change_is_reported(self) -> None:
        pred_comp = ComponentInfo("U1", "MCU", footprint="LQFP-48", pins={"1": "A"})
        truth_comp = ComponentInfo("U1", "MCU", footprint="QFN-48", pins={"1": "A"})
        report = compare_pin_net_pairs(
            NetlistGraph.build({"U1": pred_comp}, {}),
            NetlistGraph.build({"U1": truth_comp}, {}),
        )
        assert any(d.kind == "attribute" for d in report.component_diffs)

    def test_compare_components_false_skips_attribute_diffs(self) -> None:
        pred = make_graph({"R1": ["1", "2"]}, {"N": [("R1", "1"), ("R1", "2")]}, {"R1": "1k"})
        truth = make_graph({"R1": ["1", "2"]}, {"N": [("R1", "1"), ("R1", "2")]}, {"R1": "2k"})
        assert compare_pin_net_pairs(pred, truth).component_diffs
        assert not compare_pin_net_pairs(pred, truth, compare_components=False).component_diffs

    def test_connectivity_f1_helper_matches_report(self) -> None:
        truth = divider_board()
        broken = make_graph(
            {"R1": ["1", "2"], "R2": ["1", "2"], "C1": ["1", "2"], "J1": ["1", "2", "3"], "U1": ["1", "2"]},
            {
                "VIN": [("R1", "1"), ("R2", "1"), ("J1", "1")],
                "MID": [("R1", "2"), ("R2", "2"), ("C1", "2"), ("U1", "1")],
                "GND": [("J1", "2"), ("J1", "3"), ("U1", "2")],
            },
        )
        report = compare_pin_net_pairs(broken, truth)
        assert connectivity_f1(broken, truth) == (report.f1, report.precision, report.recall)

    def test_is_topologically_equivalent_requires_same_components(self) -> None:
        only_r1 = make_graph({"R1": ["1", "2"]}, {"N": [("R1", "1"), ("R1", "2")]})
        r1_and_r2 = make_graph(
            {"R1": ["1", "2"], "R2": ["1"]}, {"N": [("R1", "1"), ("R1", "2")]}
        )
        assert not is_topologically_equivalent(only_r1, r1_and_r2)

    def test_topology_equivalent_but_relabelled_unconnected_pins(self) -> None:
        a = make_graph({"J1": ["1", "2"]}, {"GND": [("J1", "1"), ("J1", "2")]})
        b = make_graph({"J1": ["1", "2"]}, {"GNDP": [("J1", "1"), ("J1", "2")]})
        assert is_topologically_equivalent(a, b)

    def test_serialized_report_is_json_safe(self) -> None:
        report = compare_pin_net_pairs(divider_board(), divider_board())
        payload = json.dumps(report.to_dict())
        assert json.loads(payload)["f1"] == 1.0
        assert report.to_dict()["net_pairs"][0]["overlap"] == 1.0


# ---------------------------------------------------------------------------
# Real 555 project netlist (captured from JLCEDA Pro 4.1.126)
# ---------------------------------------------------------------------------

needs_real_data = pytest.mark.skipif(
    not REAL_NETLIST.exists(), reason="real 555 netlist fixture not captured"
)


@needs_real_data
class TestRealJlcEdaNetlist:
    def test_parses_real_project_netlist(self) -> None:
        graph = parse_jlceda_netlist(REAL_NETLIST.read_text(encoding="utf-8"))
        graph.validate()
        assert len(graph.components) == 26
        assert len(graph.nets) == 22
        assert ("U1", "VBUS") in {(p.designator, graph.pin_to_net[p]) for p in graph.pins()}
        assert graph.components["R1"].value == "1kΩ"
        assert graph.components["R1"].footprint == "R0402"
        assert graph.components["R1"].lcsc_id == "C11702"
        assert graph.components["U2"].name == "TLC555IP-P2"
        assert graph.components["U2"].pin_numbers == frozenset(
            {"1", "2", "3", "4", "5", "6", "7", "8"}
        )
        # The 555 board's GND net is the biggest; blank pin nets were dropped.
        assert max(len(pins) for pins in graph.nets.values()) == 9
        assert "" not in graph.nets
        # Pins the real .eprj3 leaves unconnected (no wire, no label): 15 of them.
        assert len(graph.isolated_pins()) == 15
        assert PinRef("U1", "A7") in graph.isolated_pins()
        assert PinRef("U3", "1") in graph.isolated_pins()

    def test_real_netlist_self_comparison_is_perfect(self) -> None:
        graph = parse_jlceda_netlist(REAL_NETLIST.read_text(encoding="utf-8"))
        report = compare_pin_net_pairs(graph, graph)
        assert report.f1 == 1.0
        assert report.precision == 1.0
        assert report.recall == 1.0
        assert report.component_diffs == []
        assert is_topologically_equivalent(graph, graph)

    def test_real_netlist_survives_net_renaming(self) -> None:
        graph = parse_jlceda_netlist(REAL_NETLIST.read_text(encoding="utf-8"))
        renamed = {
            "components": {
                key: {
                    **comp,
                    "pinInfoMap": {
                        pin: {**record, "net": record.get("net", "") and f"X_{record['net']}"}
                        for pin, record in comp.get("pinInfoMap", {}).items()
                    },
                }
                for key, comp in json.loads(REAL_NETLIST.read_text(encoding="utf-8"))["components"].items()
            },
            "version": "2.0.0",
        }
        relabelled = parse_jlceda_netlist(renamed)
        report = compare_pin_net_pairs(relabelled, graph)
        assert report.f1 == 1.0
        assert report.missing_connections == []
        assert report.extra_connections == []

    def test_real_netlist_cut_one_trace_is_detected(self) -> None:
        raw = json.loads(REAL_NETLIST.read_text(encoding="utf-8"))
        graph = parse_jlceda_netlist(raw)
        # Detach R1.2 (LEDN) by blanking its net, as if the copper trace were cut.
        mutated = json.loads(json.dumps(raw))
        mutated["components"]["gge10"]["pinInfoMap"]["2"]["net"] = ""
        broken = parse_jlceda_netlist(mutated)
        report = compare_pin_net_pairs(broken, graph)
        assert report.f1 < 1.0
        assert report.precision == 1.0
        assert any(str(c.a) == "R1.2" or str(c.b) == "R1.2" for c in report.missing_connections)
        assert len(report.missing_connections) == 1  # LEDN had exactly two pins


# ---------------------------------------------------------------------------
# Parser error handling and format tolerance
# ---------------------------------------------------------------------------


class TestParser:
    def test_rejects_empty_payload(self) -> None:
        with pytest.raises(NetlistParseError):
            parse_jlceda_netlist("")

    def test_rejects_invalid_json(self) -> None:
        with pytest.raises(NetlistParseError):
            parse_jlceda_netlist("{not json")

    def test_rejects_non_object_root(self) -> None:
        with pytest.raises(NetlistParseError):
            parse_jlceda_netlist("[1, 2, 3]")

    def test_accepts_dict_payload(self) -> None:
        payload = {
            "components": {
                "c1": {
                    "props": {"Designator": "R1", "Value": "10k"},
                    "pinInfoMap": {
                        "1": {"number": "1", "name": "A", "net": "vin"},
                        "2": {"number": "2", "name": "B", "net": "GND"},
                    },
                }
            }
        }
        graph = parse_jlceda_netlist(payload)
        assert graph.components["R1"].value == "10k"
        assert graph.pin_to_net[PinRef("R1", "1")] == "VIN"

    def test_accepts_components_array_and_pins_dict(self) -> None:
        payload = {
            "components": [
                {
                    "id": "x1",
                    "designator": "U1",
                    "pins": {"A": {"net": "n1"}, "B": {"net": "n1"}},
                }
            ]
        }
        graph = parse_jlceda_netlist(payload)
        assert graph.components["U1"].pin_numbers == frozenset({"A", "B"})
        assert graph.nets == {"N1": frozenset({PinRef("U1", "A"), PinRef("U1", "B")})}

    def test_explicit_top_level_nets_are_honoured(self) -> None:
        payload = {
            "components": {
                "a": {"props": {"Designator": "R1"}, "pinInfoMap": {"1": {"net": "JUNK"}}},
                "b": {"props": {"Designator": "R2"}, "pinInfoMap": {"1": {"net": "JUNK"}}},
            },
            "nets": {"Real": [("R1", "1"), ("R2", "1")]},
        }
        graph = parse_jlceda_netlist(payload)
        assert graph.nets == {"REAL": frozenset({PinRef("R1", "1"), PinRef("R2", "1")})}

    def test_duplicate_designator_is_an_error(self) -> None:
        payload = {
            "components": {
                "a": {"props": {"Designator": "R1"}, "pinInfoMap": {}},
                "b": {"props": {"Designator": "R1"}, "pinInfoMap": {}},
            }
        }
        with pytest.raises(NetlistParseError):
            parse_jlceda_netlist(payload)

    def test_expression_property_is_resolved(self) -> None:
        payload = {
            "components": {
                "c": {
                    "props": {
                        "Designator": "R7",
                        "Name": "={Value}",
                        "Value": "22kΩ",
                        "FootprintName": "R0402",
                        "Supplier Part": "C25768",
                    },
                    "pinInfoMap": {},
                }
            }
        }
        comp = parse_jlceda_netlist(payload).components["R7"]
        assert comp.value == "22kΩ"
        assert comp.footprint == "R0402"
        assert comp.lcsc_id == "C25768"

    def test_unresolved_expression_keeps_text(self) -> None:
        payload = {
            "components": {
                "c": {"props": {"Designator": "U9", "Name": "={Nonexistent}"}, "pinInfoMap": {}}
            }
        }
        comp = parse_jlceda_netlist(payload).components["U9"]
        assert comp.name == "={Nonexistent}"

    def test_wrapped_value_payload_is_unwrapped(self) -> None:
        payload = {"value": {"components": {"c": {"props": {"Designator": "R1"}}}}}
        assert len(parse_jlceda_netlist(payload).components) == 1

    def test_empty_components_map_yields_empty_graph(self) -> None:
        graph = parse_jlceda_netlist('{"components": {}}')
        assert len(graph) == 0
        assert graph.nets == {}