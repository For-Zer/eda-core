"""Physical copper connectivity from parsed Gerber layers.

This is the geometry-side counterpart of the schematic netlist: it answers "which
pads are actually joined by copper on the finished board?" without trusting the
design's declared nets.  ``#1 circuit-rea`` builds on it to reconstruct a physical
netlist from a production package and score it against the original schematic.

Model
-----
Each copper feature (flash, stroke buffer, region) is a node.  Two features on the
same layer are joined when their geometry intersects.  Layers are joined through
plated holes: a plated drill whose geometry touches features on two different layers
electrically connects them (a via or a through-hole pad barrel).  Non-plated holes
never connect anything — they are standoffs and mounting holes.

The result is a set of :class:`CopperNet` objects, each holding every conductive
feature in one connected component, the layers it spans, and the drills it touches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .gerber_parser import DrillFile, DrillHit, GerberLayer

__all__ = [
    "CopperFeature",
    "CopperNet",
    "extract_copper_nets",
    "cluster_features_by_intersection",
    "features_from_layer",
]


@dataclass
class CopperFeature:
    """One conductive feature on one copper layer."""

    layer: str
    geometry: BaseGeometry
    source: str = "flash"  # "flash" | "stroke" | "region"
    attributes: dict[str, Any] = field(default_factory=dict)

    def touches(self, other: BaseGeometry) -> bool:
        return self.geometry.intersects(other)


@dataclass
class CopperNet:
    """One electrically continuous copper island spanning one or more layers."""

    id: int
    features: list[CopperFeature] = field(default_factory=list)
    drills: list[DrillHit] = field(default_factory=list)

    @property
    def layers(self) -> list[str]:
        return sorted({feature.layer for feature in self.features})

    @property
    def geometry(self) -> BaseGeometry:
        parts = [feature.geometry for feature in self.features if not feature.geometry.is_empty]
        return unary_union(parts) if parts else Polygon()

    @property
    def area(self) -> float:
        return self.geometry.area

    @property
    def pad_count(self) -> int:
        return sum(1 for feature in self.features if feature.source == "flash")

    @property
    def pads(self) -> list[CopperFeature]:
        return [feature for feature in self.features if feature.source == "flash"]

    def to_dict(self) -> dict[str, Any]:
        geometry = self.geometry
        bounds = geometry.bounds if not geometry.is_empty else None
        return {
            "id": self.id,
            "layers": self.layers,
            "feature_count": len(self.features),
            "pad_count": self.pad_count,
            "drill_count": len(self.drills),
            "drill_diameters": sorted({round(drill.diameter_mm, 6) for drill in self.drills}),
            "area_mm2": round(self.area, 4),
            "bounds": [round(value, 4) for value in bounds] if bounds else None,
        }


class _UnionFind:
    """Small union-find over integer feature indexes."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, index: int) -> int:
        parent = self._parent
        root = index
        while parent[root] != root:
            root = parent[root]
        while parent[index] != root:
            parent[index], index = root, parent[index]
        return root

    def union(self, a: int, b: int) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self._parent[root_b] = root_a

    def groups(self) -> dict[int, list[int]]:
        buckets: dict[int, list[int]] = {}
        for index in range(len(self._parent)):
            buckets.setdefault(self.find(index), []).append(index)
        return buckets


def features_from_layer(
    layer: GerberLayer, layer_name: str, *, include_strokes: bool = True
) -> list[CopperFeature]:
    """Turn a parsed copper layer into individual :class:`CopperFeature` objects.

    Each flash becomes its own feature (a pad).  Each stroke becomes a buffered feature
    at its own width — kept separate so the spatial index can answer per-segment
    queries and so a trace keeps its identity in the output.  ``G36`` regions are
    emitted whole because they are already polygons.
    """
    features: list[CopperFeature] = []
    for _code, x, y, geometry in layer.flashes:
        if geometry.is_empty:
            continue
        features.append(
            CopperFeature(
                layer=layer_name,
                geometry=geometry,
                source="flash",
                attributes={"x": round(x, 6), "y": round(y, 6)},
            )
        )
    if include_strokes:
        for _code, width, line in layer.strokes:
            if line.length <= 0:
                continue
            features.append(
                CopperFeature(
                    layer=layer_name,
                    geometry=line.buffer(
                        max(width, 0.0) / 2.0,
                        cap_style="round",
                        join_style="round",
                        quad_segs=4,
                    ),
                    source="stroke",
                    attributes={"width": round(width, 6)},
                )
            )
    for polygon in layer.regions:
        if polygon.is_empty:
            continue
        features.append(CopperFeature(layer=layer_name, geometry=polygon, source="region"))
    return features


def _spatial_query(tree: STRtree, probe: BaseGeometry) -> list[int]:
    """Return matching feature indexes from an STRtree over a same-order list.

    Shapely 2 makes an ``STRtree`` return *indexes* — as ``numpy.int64``, which is not
    an ``int`` instance — while shapely 1.x returns geometries.  Normalize both so the
    call site never has to care.
    """
    indexes: list[int] = []
    for match in tree.query(probe):
        try:
            indexes.append(int(match))  # np.int64 and plain int
        except (TypeError, ValueError):
            continue  # pragma: no cover - shapely 1.x returned geometry objects
    return indexes


def cluster_features_by_intersection(
    features: Sequence[CopperFeature],
    *,
    tolerance: float = 0.0,
) -> list[list[int]]:
    """Group feature indexes that touch *on the same layer*, via union-find.

    Features on different layers are kept apart — see :func:`extract_copper_nets` for
    why 2D overlap does not imply an electrical connection between layers.
    """
    if not features:
        return []
    union_find = _UnionFind(len(features))
    geometries = [feature.geometry for feature in features]
    tree = STRtree(geometries)

    for index, feature in enumerate(features):
        probe = feature.geometry.buffer(tolerance) if tolerance > 0 else feature.geometry
        for other_index in _spatial_query(tree, probe):
            if other_index <= index:
                continue
            if features[other_index].layer != feature.layer:
                continue
            if probe.intersects(geometries[other_index]):
                union_find.union(index, other_index)
    return [sorted(group) for group in union_find.groups().values()]


def extract_copper_nets(
    top_geoms: GerberLayer | Sequence[CopperFeature],
    bottom_geoms: GerberLayer | Sequence[CopperFeature],
    drills: DrillFile | Sequence[DrillHit],
    *,
    inner_layers: Mapping[str, GerberLayer] | None = None,
    plated_only: bool = True,
) -> list[CopperNet]:
    """Extract connected copper islands across the top/bottom layers (and inners).

    Parameters
    ----------
    top_geoms, bottom_geoms:
        Parsed copper layers (``.GTL`` / ``.GBL``) or ready-made feature sequences.
    drills:
        The drill file (or hits).  Plated hits bridge layers, non-plated ones do not.
    inner_layers:
        Optional ``{"IN1": layer, ...}`` mapping for multilayer boards.
    plated_only:
        When True (the default) only plated holes connect layers.  Set False to treat
        every hole as a potential bridge, for packages that omit the plating annotation.

    Nats are returned largest-first so callers get the ground/power planes early.
    """
    features: list[CopperFeature] = []
    features.extend(_as_features(top_geoms, "TOP"))
    features.extend(_as_features(bottom_geoms, "BOTTOM"))
    for name, layer in (inner_layers or {}).items():
        features.extend(_as_features(layer, name))

    hits = list(drills.hits) if isinstance(drills, DrillFile) else list(drills)
    if plated_only:
        bridging = [hit for hit in hits if hit.plated]
    else:
        bridging = [hit for hit in hits if hit.plated is not False]

    if not features:
        return []

    union_find = _UnionFind(len(features))
    geometries = [feature.geometry for feature in features]
    tree = STRtree(geometries)

    # 1) Same-layer contact.  Features on different layers are *not* joined by 2D
    # overlap: top and bottom copper occupy the same XY footprint but are separated by
    # the board substrate, so only a plated hole can connect them.
    for index, feature in enumerate(features):
        for other_index in _spatial_query(tree, feature.geometry):
            if other_index <= index:
                continue
            if features[other_index].layer != feature.layer:
                continue
            if geometries[other_index].intersects(feature.geometry):
                union_find.union(index, other_index)

    # 2) Cross-layer contact through plated holes.
    has_multiple_layers = len({feature.layer for feature in features}) > 1
    drill_hits: dict[int, list[DrillHit]] = {}
    for hit in hits:
        hole_geometry = hit.geometry
        if hole_geometry.is_empty:
            continue
        touched_indexes = [
            index
            for index in _spatial_query(tree, hole_geometry)
            if hole_geometry.intersects(geometries[index])
        ]
        if not touched_indexes:
            continue
        touched_layers = {features[index].layer for index in touched_indexes}
        roots = {union_find.find(index) for index in touched_indexes}
        for index in touched_indexes:
            drill_hits.setdefault(union_find.find(index), []).append(hit)
        if has_multiple_layers and hit in bridging and len(touched_layers) >= 2:
            first = touched_indexes[0]
            for index in touched_indexes[1:]:
                union_find.union(first, index)
            del roots

    # 3) Materialize the nets, joining each drill to its final component.
    buckets = union_find.groups()
    net_drills: dict[int, list[DrillHit]] = {}
    for root, attached in drill_hits.items():
        final_root = union_find.find(root)
        bucket = net_drills.setdefault(final_root, [])
        for hit in attached:
            if hit not in bucket:
                bucket.append(hit)

    nets: list[CopperNet] = []
    for order, (root, indexes) in enumerate(
        sorted(buckets.items(), key=lambda item: (-len(item[1]), item[0]))
    ):
        nets.append(
            CopperNet(
                id=order,
                features=[features[index] for index in indexes],
                drills=list(net_drills.get(root, [])),
            )
        )
    return nets


def _as_features(
    source: GerberLayer | Sequence[CopperFeature], layer_name: str
) -> list[CopperFeature]:
    if isinstance(source, GerberLayer):
        return features_from_layer(source, layer_name)
    return list(source)