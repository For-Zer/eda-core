"""Unified .eprj3 / netlist representation and pin-net equivalence comparison engine."""

from .comparator import (
    ComponentDiff,
    Connection,
    NetlistDiffReport,
    compare_pin_net_pairs,
    connectivity_f1,
    is_topologically_equivalent,
    net_alignment,
)
from .models import (
    ComponentInfo,
    NetlistGraph,
    NetlistModelError,
    PinRef,
    normalize_designator,
    normalize_net_name,
    normalize_pin,
)
from .parser import NetlistParseError, export_netlist_from_project, parse_jlceda_netlist

__all__ = [
    "ComponentInfo",
    "ComponentDiff",
    "Connection",
    "NetlistDiffReport",
    "NetlistGraph",
    "NetlistModelError",
    "NetlistParseError",
    "PinRef",
    "compare_pin_net_pairs",
    "connectivity_f1",
    "export_netlist_from_project",
    "is_topologically_equivalent",
    "net_alignment",
    "normalize_designator",
    "normalize_net_name",
    "normalize_pin",
    "parse_jlceda_netlist",
]