"""Pin–net comparison engine with a net-name-agnostic connectivity F1.

The core metric is built on *unordered pin pairs per net*: a net of ``n`` pins
contributes ``n*(n-1)/2`` pairs.  Comparing pair sets measures **pure electrical
connectivity**, so a renamed net (``SYS`` vs ``VCC``), a net-label rewiring, or a
student's equivalent fix all score F1 = 1.0 as long as the same pins end up on the
same conductors.  Single-pin nets contribute no pair, matching topology: a lone
pin is electrically isolated regardless of the label it carries.

Alongside the aggregate numbers the report carries the concrete differences — the
missing/extra connections in net-name form, the component set and attribute/value
deltas — so a downstream grader can explain *why* a score was lost.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .models import ComponentInfo, NetlistGraph, PinRef, normalize_designator

__all__ = [
    "NetlistDiffReport",
    "ComponentDiff",
    "Connection",
    "compare_pin_net_pairs",
    "is_topologically_equivalent",
    "net_alignment",
    "connectivity_f1",
]


@dataclass(frozen=True, order=True)
class Connection:
    """One undirected connection between two pins, with the net that carries it."""

    a: PinRef
    b: PinRef
    net: str = ""

    @classmethod
    def of(cls, a: PinRef, b: PinRef, net: str = "") -> "Connection":
        first, second = sorted((a, b))
        return cls(first, second, net)

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.a} <-> {self.b}" + (f" [{self.net}]" if self.net else "")


@dataclass(frozen=True)
class ComponentDiff:
    """A per-component difference between prediction and truth."""

    designator: str
    kind: str  # "missing" | "extra" | "value" | "attribute" | "pins"
    predicted: Any = None
    truth: Any = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "designator": self.designator,
            "kind": self.kind,
            "predicted": self.predicted,
            "truth": self.truth,
            "detail": self.detail,
        }


@dataclass
class NetlistDiffReport:
    """Result of :func:`compare_pin_net_pairs`."""

    f1: float
    precision: float
    recall: float
    matched_nets: int = 0
    predicted_net_count: int = 0
    truth_net_count: int = 0
    comparable_net_count: int = 0
    matched_connections: int = 0
    predicted_connection_count: int = 0
    truth_connection_count: int = 0
    missing_connections: list[Connection] = field(default_factory=list)
    extra_connections: list[Connection] = field(default_factory=list)
    component_diffs: list[ComponentDiff] = field(default_factory=list)
    net_pairs: list[tuple[str, str, float]] = field(default_factory=list)
    name_agnostic: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def exact(self) -> bool:
        return self.f1 == 1.0 and not self.missing_connections and not self.extra_connections

    def to_dict(self) -> dict[str, Any]:
        return {
            "f1": round(self.f1, 6),
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "matched_nets": self.matched_nets,
            "predicted_net_count": self.predicted_net_count,
            "truth_net_count": self.truth_net_count,
            "comparable_net_count": self.comparable_net_count,
            "matched_connections": self.matched_connections,
            "predicted_connection_count": self.predicted_connection_count,
            "truth_connection_count": self.truth_connection_count,
            "missing_connections": [
                {"a": str(c.a), "b": str(c.b), "net": c.net} for c in self.missing_connections
            ],
            "extra_connections": [
                {"a": str(c.a), "b": str(c.b), "net": c.net} for c in self.extra_connections
            ],
            "component_diffs": [d.to_dict() for d in self.component_diffs],
            "net_pairs": [
                {"predicted": p, "truth": t, "overlap": round(o, 6)} for p, t, o in self.net_pairs
            ],
            "name_agnostic": self.name_agnostic,
            "metadata": dict(self.metadata),
        }

    def summary(self) -> str:
        return (
            f"F1={self.f1:.4f} (P={self.precision:.4f}, R={self.recall:.4f}); "
            f"matched_nets={self.matched_nets}/{self.comparable_net_count} "
            f"(of {self.truth_net_count} truth nets); "
            f"missing={len(self.missing_connections)} extra={len(self.extra_connections)} "
            f"component_diffs={len(self.component_diffs)}"
        )


def _pairs_by_net(graph: NetlistGraph) -> dict[frozenset[PinRef], str]:
    """Map each net's pin set -> a deterministic net name (largest name wins ties)."""
    out: dict[frozenset[PinRef], str] = {}
    for net, pins in graph.nets.items():
        if len(pins) < 2:
            continue
        existing = out.get(pins)
        if existing is None or net < existing:
            out[pins] = net
    return out


def _connection_set(graph: NetlistGraph) -> dict[Connection, str]:
    """All unordered same-net pin pairs, keyed by up-to-order pin identity."""
    conns: dict[tuple[PinRef, PinRef], str] = {}
    for net, pins in graph.nets.items():
        ordered = sorted(pins)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                conns[(ordered[i], ordered[j])] = net
    return conns


def _f1(precision: float, recall: float) -> float:
    if precision <= 0.0 or recall <= 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _score(matched: int, predicted: int, truth: int) -> tuple[float, float, float]:
    if predicted == 0 and truth == 0:
        return 1.0, 1.0, 1.0
    precision = matched / predicted if predicted else 0.0
    recall = matched / truth if truth else 0.0
    return _f1(precision, recall), precision, recall


def net_alignment(
    pred: NetlistGraph, truth: NetlistGraph
) -> list[tuple[str, str, float]]:
    """Greedily align predicted nets to truth nets by pin-set Jaccard overlap.

    Returns ``(predicted_net, truth_net, overlap)`` triples in descending overlap,
    one-to-one.  With renamed nets a perfect connectome yields overlap 1.0 pairs.
    """
    pred_nets = {n: p for n, p in pred.nets.items() if len(p) >= 2}
    truth_nets = {n: p for n, p in truth.nets.items() if len(p) >= 2}
    candidates: list[tuple[float, str, str]] = []
    for pname, ppins in pred_nets.items():
        for tname, tpins in truth_nets.items():
            union = ppins | tpins
            if not union:
                continue
            overlap = len(ppins & tpins) / len(union)
            if overlap > 0:
                candidates.append((overlap, pname, tname))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_pred: set[str] = set()
    used_truth: set[str] = set()
    aligned: list[tuple[str, str, float]] = []
    for overlap, pname, tname in candidates:
        if pname in used_pred or tname in used_truth:
            continue
        used_pred.add(pname)
        used_truth.add(tname)
        aligned.append((pname, tname, overlap))
    return aligned


_PIN_NAME_KEYS = ("Pin Name", "name", "pinName")
_SKIP_PROP_KEYS = frozenset(
    {
        "Unique ID",
        "Channel ID",
        "Group ID",
        "3D Model",
        "3D Model Title",
        "3D Model Transform",
        "Add into BOM",
        "Convert to PCB",
    }
)


def _component_diffs(pred: NetlistGraph, truth: NetlistGraph) -> list[ComponentDiff]:
    diffs: list[ComponentDiff] = []
    pred_keys = set(pred.components)
    truth_keys = set(truth.components)

    for designator in sorted(truth_keys - pred_keys):
        diffs.append(
            ComponentDiff(
                designator=designator,
                kind="missing",
                truth=_describe_component(truth.components[designator]),
                detail=f"{designator} is present in truth but absent from prediction",
            )
        )
    for designator in sorted(pred_keys - truth_keys):
        diffs.append(
            ComponentDiff(
                designator=designator,
                kind="extra",
                predicted=_describe_component(pred.components[designator]),
                detail=f"{designator} is present in prediction but absent from truth",
            )
        )

    for designator in sorted(truth_keys & pred_keys):
        predicted = pred.components[designator]
        actual = truth.components[designator]

        if predicted.value != actual.value:
            diffs.append(
                ComponentDiff(
                    designator=designator,
                    kind="value",
                    predicted=predicted.value,
                    truth=actual.value,
                    detail=f"{designator}.Value {predicted.value!r} != {actual.value!r}",
                )
            )
        if predicted.footprint != actual.footprint:
            diffs.append(
                ComponentDiff(
                    designator=designator,
                    kind="attribute",
                    predicted={"footprint": predicted.footprint},
                    truth={"footprint": actual.footprint},
                    detail=f"{designator} footprint changed",
                )
            )
        if predicted.lcsc_id != actual.lcsc_id:
            diffs.append(
                ComponentDiff(
                    designator=designator,
                    kind="attribute",
                    predicted={"lcsc_id": predicted.lcsc_id},
                    truth={"lcsc_id": actual.lcsc_id},
                    detail=f"{designator} LCSC part changed",
                )
            )

        if predicted.pin_numbers != actual.pin_numbers:
            diffs.append(
                ComponentDiff(
                    designator=designator,
                    kind="pins",
                    predicted=sorted(predicted.pin_numbers),
                    truth=sorted(actual.pin_numbers),
                    detail=f"{designator} pin set changed",
                )
            )

        for key in sorted(set(predicted.props) | set(actual.props)):
            if key in _SKIP_PROP_KEYS:
                continue
            pvalue = predicted.props.get(key)
            tvalue = actual.props.get(key)
            if pvalue == tvalue:
                continue
            diffs.append(
                ComponentDiff(
                    designator=designator,
                    kind="attribute",
                    predicted={key: pvalue},
                    truth={key: tvalue},
                    detail=f"{designator}.{key} changed",
                )
            )
    return diffs


def _describe_component(comp: ComponentInfo) -> dict[str, Any]:
    return {
        "designator": comp.designator,
        "name": comp.name,
        "value": comp.value,
        "lcsc_id": comp.lcsc_id,
        "footprint": comp.footprint,
        "pins": len(comp.pins),
    }


def compare_pin_net_pairs(
    pred: NetlistGraph,
    truth: NetlistGraph,
    *,
    compare_components: bool = True,
) -> NetlistDiffReport:
    """Compare two netlists by electrical connectivity (net names are ignored).

    ``precision = |pred ∩ truth| / |pred|`` and ``recall = |pred ∩ truth| / |truth|``
    over the unordered same-net pin-pair sets, with F1 the harmonic mean.  When both
    sides are empty the score is 1.0 by convention.

    Set ``compare_components=False`` to score connectivity alone (no value /
    attribute diffs), which is what a pure ``is_topologically_equivalent`` caller
    wants.
    """
    pred_conns = _connection_set(pred)
    truth_conns = _connection_set(truth)

    pred_keys = set(pred_conns)
    truth_keys = set(truth_conns)
    matched = pred_keys & truth_keys

    f1, precision, recall = _score(len(matched), len(pred_keys), len(truth_keys))

    missing = [
        Connection.of(a, b, truth_conns[(a, b)]) for (a, b) in sorted(truth_keys - pred_keys)
    ]
    extra = [
        Connection.of(a, b, pred_conns[(a, b)]) for (a, b) in sorted(pred_keys - truth_keys)
    ]

    pred_by_set = _pairs_by_net(pred)
    truth_by_set = _pairs_by_net(truth)
    matched_nets = sum(1 for pins in pred_by_set if pins in truth_by_set)
    # Only nets with >= 2 pins can contribute pairs, so single-pin nets are excluded
    # from the alignment denominator (they carry no connectivity information).
    comparable = len(truth_by_set)

    report = NetlistDiffReport(
        f1=f1,
        precision=precision,
        recall=recall,
        matched_nets=matched_nets,
        predicted_net_count=len(pred.nets),
        truth_net_count=len(truth.nets),
        comparable_net_count=comparable,
        matched_connections=len(matched),
        predicted_connection_count=len(pred_keys),
        truth_connection_count=len(truth_keys),
        missing_connections=missing,
        extra_connections=extra,
        net_pairs=net_alignment(pred, truth),
        name_agnostic=True,
        metadata={
            "predicted_components": len(pred.components),
            "truth_components": len(truth.components),
        },
    )
    if compare_components:
        report.component_diffs = _component_diffs(pred, truth)
    return report


def connectivity_f1(a: NetlistGraph, b: NetlistGraph) -> tuple[float, float, float]:
    """Convenience tuple ``(f1, precision, recall)`` for connectivity only."""
    report = compare_pin_net_pairs(a, b, compare_components=False)
    return report.f1, report.precision, report.recall


def is_topologically_equivalent(a: NetlistGraph, b: NetlistGraph) -> bool:
    """True when two netlists partition the same pins into the same nets.

    Deliberately ignores net names, component values, and component attributes — the
    question is whether the *electrical topology* matches.

    The comparison is:

    1. identical component designator set and identical per-component pin sets;
    2. identical partition of connected pins into nets (as a set of frozensets).

    That second condition is exactly ``F1 == 1.0`` on the pin-pair metric plus an
    equal pin universe, which is what we check to keep one source of truth.
    """
    if set(a.components) != set(b.components):
        return False
    for designator in a.components:
        if a.components[designator].pin_numbers != b.components[designator].pin_numbers:
            return False
    a_pins = a.pins()
    b_pins = b.pins()
    if a_pins != b_pins:
        return False
    a_partition = {frozenset(p) for p in a.nets.values() if len(p) >= 2}
    b_partition = {frozenset(p) for p in b.nets.values() if len(p) >= 2}
    if a_partition != b_partition:
        return False
    # Same partition + same pin universe implies the identical pair set; assert it so
    # that this function and the F1 metric can never silently drift apart.
    return compare_pin_net_pairs(a, b, compare_components=False).f1 == 1.0