"""Canonical, tool-independent netlist model.

Everything that touches a schematic — the JLCEDA JSON netlist, a reconstructed
physical netlist from Gerber geometry, or a student's answer sheet — is reduced to
these three dataclasses so that downstream comparison never has to know about
vendor-specific shapes.

Normalization rules (applied at construction, never at comparison time):

* designators are stripped and upper-cased (``"r1"`` -> ``"R1"``);
* pin numbers are stripped, case preserved (EDA pin numbers are case-bearing,
  e.g. a Type-C receptacle has both ``A1B12`` and ``B1A12``);
* net names are stripped, internal whitespace collapsed and upper-cased
  (``" gnd "`` -> ``"GND"``, ``"VBUS  in"`` -> ``"VBUS IN"``);
* pins belonging to an empty/blank net are simply absent from every net.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping

__all__ = [
    "PinRef",
    "ComponentInfo",
    "NetlistGraph",
    "NetlistModelError",
    "normalize_net_name",
    "normalize_designator",
    "normalize_pin",
]


class NetlistModelError(ValueError):
    """Raised when netlist data is internally inconsistent."""


_WS_RE = re.compile(r"\s+")


def normalize_net_name(raw: str | None) -> str:
    """Canonical network name: strip, collapse internal whitespace, upper-case."""
    if raw is None:
        return ""
    return _WS_RE.sub(" ", str(raw).strip()).upper()


def normalize_designator(raw: str | None) -> str:
    """Canonical component designator: strip and upper-case."""
    if raw is None:
        return ""
    return str(raw).strip().upper()


def normalize_pin(raw: str | None) -> str:
    """Canonical pin number: strip only (pin numbers are case-bearing)."""
    if raw is None:
        return ""
    return str(raw).strip()


@dataclass(frozen=True, order=True)
class PinRef:
    """A single electrical pin, addressed by component designator + pin number."""

    designator: str
    pin: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "designator", normalize_designator(self.designator))
        object.__setattr__(self, "pin", normalize_pin(self.pin))
        if not self.designator or not self.pin:
            raise NetlistModelError(f"PinRef needs both designator and pin, got {self!r}")

    @classmethod
    def parse(cls, text: str) -> "PinRef":
        """Parse ``"R1.2"`` (or ``"R1:2"`` / ``"R1/2"``) into a :class:`PinRef`."""
        for sep in (".", ":", "/"):
            head, found, tail = str(text).rpartition(sep)
            if found and head.strip() and tail.strip():
                return cls(head, tail)
        raise NetlistModelError(f"Cannot parse pin reference from {text!r}")

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.designator}.{self.pin}"

    def to_dict(self) -> dict[str, str]:
        return {"designator": self.designator, "pin": self.pin}


@dataclass(frozen=True)
class ComponentInfo:
    """A placed component and its electrical pins.

    ``pins`` maps pin number -> pin name (``"1"`` -> ``"GND"``); the mapping is a
    plain dict and must be treated as read-only.
    """

    designator: str
    name: str
    value: str | None = None
    lcsc_id: str | None = None
    footprint: str | None = None
    pins: Mapping[str, str] = field(default_factory=dict)
    props: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "designator", normalize_designator(self.designator))
        if not self.designator:
            raise NetlistModelError("ComponentInfo requires a designator")
        object.__setattr__(self, "pins", {normalize_pin(k): str(v) for k, v in self.pins.items()})
        object.__setattr__(self, "name", str(self.name or ""))
        for attr in ("value", "lcsc_id", "footprint"):
            raw = getattr(self, attr)
            object.__setattr__(self, attr, None if raw is None or str(raw).strip() == "" else str(raw).strip())

    @property
    def pin_numbers(self) -> frozenset[str]:
        return frozenset(self.pins)

    def to_dict(self) -> dict[str, Any]:
        return {
            "designator": self.designator,
            "name": self.name,
            "value": self.value,
            "lcsc_id": self.lcsc_id,
            "footprint": self.footprint,
            "pins": dict(self.pins),
        }


@dataclass
class NetlistGraph:
    """A canonical netlist: components plus their pin<->net assignment.

    ``nets`` and ``pin_to_net`` are two views of the same relation.  Construct the
    graph through :meth:`build` (or the parser) so that both stay in sync; the
    constructor accepts both for the cases where a caller already holds the
    canonical form.
    """

    components: dict[str, ComponentInfo] = field(default_factory=dict)
    nets: dict[str, frozenset[PinRef]] = field(default_factory=dict)
    pin_to_net: dict[PinRef, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.components = {normalize_designator(k): v for k, v in self.components.items()}
        self.nets = {normalize_net_name(k): frozenset(v) for k, v in self.nets.items() if k}
        if not self.pin_to_net and self.nets:
            for net, pins in self.nets.items():
                for pin in pins:
                    self.pin_to_net[pin] = net
        if not self.nets and self.pin_to_net:
            grouped: dict[str, set[PinRef]] = {}
            for pin, net in self.pin_to_net.items():
                name = normalize_net_name(net)
                if name:
                    grouped.setdefault(name, set()).add(pin)
            self.nets = {k: frozenset(v) for k, v in grouped.items()}

    # -- construction ------------------------------------------------------
    @classmethod
    def build(
        cls,
        components: Mapping[str, ComponentInfo],
        pin_to_net: Mapping[PinRef, str],
        metadata: Mapping[str, Any] | None = None,
    ) -> "NetlistGraph":
        """Build a graph from components and a pin->net mapping (the parser's path)."""
        grouped: dict[str, set[PinRef]] = {}
        clean: dict[PinRef, str] = {}
        for pin, raw_net in pin_to_net.items():
            net = normalize_net_name(raw_net)
            if not net:
                continue
            clean[PinRef(pin.designator, pin.pin)] = net
            grouped.setdefault(net, set()).add(PinRef(pin.designator, pin.pin))
        return cls(
            components={k: v for k, v in components.items()},
            nets={k: frozenset(v) for k, v in grouped.items()},
            pin_to_net=clean,
            metadata=dict(metadata or {}),
        )

    # -- queries -----------------------------------------------------------
    def pins(self) -> frozenset[PinRef]:
        """Every pin that participates in at least one (non-blank) net."""
        return frozenset(self.pin_to_net)

    def all_component_pins(self) -> frozenset[PinRef]:
        """Every pin declared by a known component, connected or not."""
        return frozenset(
            PinRef(designator, pin)
            for designator, comp in self.components.items()
            for pin in comp.pins
        )

    def isolated_pins(self) -> frozenset[PinRef]:
        """Declared pins that are on no net at all (or on a blank net)."""
        return self.all_component_pins() - self.pins()

    def net_of(self, pin: PinRef) -> str | None:
        return self.pin_to_net.get(PinRef(pin.designator, pin.pin))

    def pins_of_net(self, net: str) -> frozenset[PinRef]:
        return self.nets.get(normalize_net_name(net), frozenset())

    def component(self, designator: str) -> ComponentInfo | None:
        return self.components.get(normalize_designator(designator))

    def net_sizes(self) -> dict[int, int]:
        """Histogram: net pin-count -> number of nets."""
        hist: dict[int, int] = {}
        for pins in self.nets.values():
            hist[len(pins)] = hist.get(len(pins), 0) + 1
        return dict(sorted(hist.items()))

    def validate(self) -> None:
        """Raise :class:`NetlistModelError` if the two net views disagree."""
        derived = {pin: net for net, pins in self.nets.items() for pin in pins}
        if derived != self.pin_to_net:
            only_map = set(self.pin_to_net.items()) - set(derived.items())
            only_nets = set(derived.items()) - set(self.pin_to_net.items())
            raise NetlistModelError(
                f"nets/pin_to_net disagree: pin_to_net-only={sorted(map(str, only_map))[:5]}, "
                f"nets-only={sorted(map(str, only_nets))[:5]}"
            )
        unknown = {p.designator for p in self.pin_to_net} - set(self.components)
        if unknown:
            raise NetlistModelError(f"pins reference unknown components: {sorted(unknown)}")

    # -- serialization -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "components": {k: v.to_dict() for k, v in sorted(self.components.items())},
            "nets": {
                net: [str(p) for p in sorted(pins)] for net, pins in sorted(self.nets.items())
            },
            "pin_to_net": {
                str(pin): net
                for pin, net in sorted(
                    self.pin_to_net.items(), key=lambda item: (item[0].designator, item[0].pin)
                )
            },
            "metadata": dict(self.metadata),
        }

    def summary(self) -> str:
        sizes = self.net_sizes()
        return (
            f"{len(self.components)} components, {len(self.nets)} nets, "
            f"{len(self.pin_to_net)} connected pins, {len(self.isolated_pins())} isolated pins, "
            f"net sizes {dict(list(sizes.items())[:8])}"
        )

    def __iter__(self) -> Iterator[ComponentInfo]:
        for designator in sorted(self.components):
            yield self.components[designator]

    def __len__(self) -> int:
        return len(self.components)


def pin_net_key(pin: PinRef) -> PinRef:  # pragma: no cover - compatibility shim
    """Sort key helper kept for API symmetry (identity function)."""
    return pin