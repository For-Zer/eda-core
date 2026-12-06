"""Router-oriented DFM measurements: slot width, corner fillets and FR4 bridges.

All answers come from the real geometry, which is what a routing bit and the panel's
remaining material actually see.

**Slot width.**  Sample the boundary, cast the inward normal from each sample, and keep
the shortest chord that leaves the cutout again.  That chord is the wall-to-wall
passage a round bit must fit through, measured perpendicular to the wall.  The inward
direction is resolved per sample by testing which side of the wall lies inside the
polygon, so the result does not depend on the ring's winding order.

**Corner fillet.**  A convex corner that a router cannot cut is a vertex where two
*edges* meet — both adjacent segments are genuine edge lengths rather than the short
chords of a discretized arc.  At such a vertex the fillet radius is zero.  Where the
boundary is a discretized arc, the local radius is recovered by a three-point
circumcircle fit, which is how a designed fillet is distinguished from a sharp corner.

**FR4 bridge.**  Two routed openings that pass close to each other leave a thin rib of
FR4 between them.  That rib is unsupported material on a part that gets screwed down and
handled, so it snaps.  :func:`bridge_gap` measures the rib (``None`` when the openings
overlap into one void) and :func:`edge_gap` measures the material left between a cutout
and the panel's routed edge.
"""

from __future__ import annotations

import math
from typing import Iterator, Sequence

from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

__all__ = [
    "interior_angle_degrees",
    "minimum_slot_width",
    "sample_boundary",
    "corner_fillets",
    "sharp_corners",
    "bridge_gap",
    "edge_gap",
    "MIN_CUTOUT_BRIDGE_MM",
    "BRIDGE_WARNING_MM",
    "MIN_EDGE_BRIDGE_MM",
]

ANGLE_EPS_DEG = 1e-6
#: Vertices closer than this are treated as arc chords rather than meeting edges.
ARC_CHORD_MAX_MM = 0.12
#: Longest fillet radius this module will try to recover from an arc fit.
MAX_FILLET_RADIUS_MM = 2.5
DEFAULT_SAMPLE_STEP_MM = 0.05
#: Measurement tolerance for pass/fail comparisons.
#:
#: Curved boundaries reach us as inscribed polygons, so a measured width is always
#: slightly *under* the true dimension (a 0.8 mm circle sampled with 32 segments per
#: quadrant measures ~0.7998 mm).  A rule must not reject a feature that is exactly at
#: the limit because of that discretization, so comparisons allow this much slack.
MEASUREMENT_TOLERANCE_MM = 0.005

#: Narrowest FR4 rib that JLC will reliably leave standing between two routed openings.
#: Below a 0.8 mm bit diameter the rib is narrower than the tool that cut either side of
#: it, so the fab cannot guarantee it survives routing, let alone assembly.
MIN_CUTOUT_BRIDGE_MM = 0.8

#: Rib width below which a warning is raised: a 0.8 mm rib is routable but fragile, and
#: JLC's own guidance asks for about 1.2 mm wherever the design has the room.
BRIDGE_WARNING_MM = 1.2

#: Material that must remain between a routed opening and the panel's outer edge.
MIN_EDGE_BRIDGE_MM = 0.8

#: Overlap area above which two cutouts are treated as one void rather than a zero-width
#: bridge.  The epsilon absorbs polygon rounding from ``buffer(0)``.
_OVERLAP_AREA_MM2 = 1e-9


def _polygon_of(geometry: BaseGeometry) -> Polygon | None:
    """Largest polygonal component of ``geometry`` (``None`` when there is none)."""
    if geometry is None or geometry.is_empty:
        return None
    usable = geometry.buffer(0)
    if usable.is_empty:
        return None
    if isinstance(usable, Polygon):
        return usable
    polygons = [part for part in getattr(usable, "geoms", []) if isinstance(part, Polygon)]
    if not polygons:
        return None
    return max(polygons, key=lambda part: part.area)


def _ring(polygon: Polygon) -> list[tuple[float, float]]:
    """Exterior ring vertices without the repeated closing point."""
    coords = list(polygon.exterior.coords)
    if len(coords) > 1 and coords[0] == coords[-1]:
        coords = coords[:-1]
    return [(float(x), float(y)) for x, y in coords]


def interior_angle_degrees(
    prev_point: Sequence[float],
    point: Sequence[float],
    next_point: Sequence[float],
) -> float:
    """Angle at ``point`` between the segments to its two neighbours, in degrees.

    Always the smaller angle (0..180), so it reads the same for either winding order.
    """
    v1 = (prev_point[0] - point[0], prev_point[1] - point[1])
    v2 = (next_point[0] - point[0], next_point[1] - point[1])
    len1 = math.hypot(*v1)
    len2 = math.hypot(*v2)
    if len1 <= 1e-12 or len2 <= 1e-12:
        return 180.0
    dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (len1 * len2)
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def _inward_normal(polygon: Polygon, point: Point, tangent: tuple[float, float]) -> tuple[float, float]:
    """Pick the normal that points into ``polygon`` at ``point``."""
    for candidate in ((-tangent[1], tangent[0]), (tangent[1], -tangent[0])):
        probe = Point(point.x + candidate[0] * 0.01, point.y + candidate[1] * 0.01)
        if polygon.contains(probe):
            return candidate
    # Degenerate boundary (zero-width sliver): either normal is as good as the other.
    return (-tangent[1], tangent[0])


def sample_boundary(
    polygon: BaseGeometry,
    *,
    step_mm: float = DEFAULT_SAMPLE_STEP_MM,
    max_samples: int = 4000,
) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """Sample ``(point, inward_normal, tangent)`` around a cutout boundary."""
    usable = _polygon_of(polygon)
    if usable is None:
        return []
    exterior = usable.exterior
    total = exterior.length
    if total <= 0:
        return []
    count = max(8, min(int(total / max(step_mm, 1e-6)), max_samples))
    delta = min(step_mm, max(total / count, 1e-6)) * 0.5
    samples: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
    for index in range(count):
        distance = total * index / count
        point = exterior.interpolate(distance)
        ahead = exterior.interpolate((distance + delta) % total)
        behind = exterior.interpolate((distance - delta) % total)
        tangent = (ahead.x - behind.x, ahead.y - behind.y)
        norm = math.hypot(*tangent)
        if norm <= 1e-12:
            continue
        unit = (tangent[0] / norm, tangent[1] / norm)
        samples.append(((point.x, point.y), _inward_normal(usable, point, unit), unit))
    return samples


def _line_parts(geometry: BaseGeometry) -> Iterator[LineString]:
    if isinstance(geometry, LineString):
        yield geometry
    elif isinstance(geometry, MultiLineString):
        yield from geometry.geoms
    else:
        for part in getattr(geometry, "geoms", []):
            yield from _line_parts(part)


def minimum_slot_width(
    polygon: BaseGeometry,
    *,
    step_mm: float = DEFAULT_SAMPLE_STEP_MM,
    max_samples: int = 1500,
) -> float:
    """The narrowest straight passage through a cutout, in mm.

    A slot returns its width, a disc its diameter, and an L-shaped cutout the narrowest
    of its legs.  Returns ``0.0`` for degenerate (zero-area) input.
    """
    usable = _polygon_of(polygon)
    if usable is None:
        return 0.0
    shortest = math.inf
    for (x, y), inward, _tangent in sample_boundary(
        usable, step_mm=step_mm, max_samples=max_samples
    ):
        reach = usable.exterior.length
        ray = LineString([(x, y), (x + inward[0] * reach, y + inward[1] * reach)])
        intersection = ray.intersection(usable)
        if intersection.is_empty:
            continue
        for part in _line_parts(intersection):
            for coord in part.coords:
                along = (coord[0] - x) * inward[0] + (coord[1] - y) * inward[1]
                if along > 1e-9 and along < shortest:
                    shortest = along
    return 0.0 if math.isinf(shortest) else shortest


def _circumradius(
    a: Sequence[float], b: Sequence[float], c: Sequence[float]
) -> float | None:
    """Radius of the circle through three points, or ``None`` when they are collinear."""
    ax, ay = a[0], a[1]
    bx, by = b[0], b[1]
    cx, cy = c[0], c[1]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return None
    ux = (
        (ax * ax + ay * ay) * (by - cy)
        + (bx * bx + by * by) * (cy - ay)
        + (cx * cx + cy * cy) * (ay - by)
    ) / d
    uy = (
        (ax * ax + ay * ay) * (cx - bx)
        + (bx * bx + by * by) * (ax - cx)
        + (cx * cx + cy * cy) * (bx - ax)
    ) / d
    return math.hypot(ax - ux, ay - uy)


def corner_fillets(
    polygon: BaseGeometry,
) -> list[tuple[tuple[float, float], float, float]]:
    """Return ``(corner_point, angle_deg, fillet_radius_mm)`` for every convex corner.

    Arc geometry is handled in two steps:

    1. Vertices whose two adjacent chords are both shorter than
       :data:`ARC_CHORD_MAX_MM` belong to a *discretized arc run*; a circle is fitted
       through the run to recover the designed radius.
    2. A convex vertex that is not itself an arc vertex is a *junction*: it either ends
       an arc run (its fillet radius is that run's radius) or joins two real edges, in
       which case the fillet radius is zero — a sharp corner a round bit cannot cut.

    Junctions are the only vertices reported, so a purely circular cutout yields no
    corners (correctly: it needs no fillet) and a discretized arc contributes one entry
    per end instead of one per chord.
    """
    usable = _polygon_of(polygon)
    if usable is None:
        return []
    ring = _ring(usable)
    count = len(ring)
    if count < 3:
        return []

    turns = _turn_directions(ring)
    edge_lengths = [
        math.dist(ring[index], ring[(index + 1) % count]) for index in range(count)
    ]
    is_arc_vertex = [
        edge_lengths[(index - 1) % count] < ARC_CHORD_MAX_MM
        and edge_lengths[index] < ARC_CHORD_MAX_MM
        for index in range(count)
    ]

    run_radius = _arc_run_radii(ring, is_arc_vertex)

    results: list[tuple[tuple[float, float], float, float]] = []
    for index in range(count):
        if is_arc_vertex[index]:
            continue  # interior of a discretized arc, not a junction
        point = ring[index]
        prev_point = ring[(index - 1) % count]
        next_point = ring[(index + 1) % count]
        angle = interior_angle_degrees(prev_point, point, next_point)
        if angle >= 180.0 - ANGLE_EPS_DEG or turns[index] <= 0:
            continue  # straight or concave
        prev_is_arc = is_arc_vertex[(index - 1) % count]
        next_is_arc = is_arc_vertex[(index + 1) % count]
        if prev_is_arc or next_is_arc:
            # Junction between an arc and a real edge: adopt the arc's radius.
            radius = run_radius.get(index)
            if radius is None:
                radius = _neighbour_run_radius(ring, is_arc_vertex, run_radius, index)
            if radius is None:
                radius = 0.0
            results.append((point, angle, radius))
            continue
        results.append((point, angle, 0.0))
    return results


def _arc_run_radii(
    ring: list[tuple[float, float]], is_arc_vertex: list[bool]
) -> dict[int, float]:
    """Fit a circle to each cyclic run of arc vertices.

    Returns a mapping from every vertex index inside or immediately bordering a run to
    the recovered radius, so a junction can look up the arc it terminates.
    """
    count = len(ring)
    radii: dict[int, float] = {}
    visited = [False] * count
    for start in range(count):
        if not is_arc_vertex[start] or visited[start]:
            continue
        run: list[int] = []
        index = start
        while is_arc_vertex[index] and not visited[index]:
            visited[index] = True
            run.append(index)
            index = (index + 1) % count
        if len(run) < 3:
            # Too few chord vertices to fit: treat the endpoints as sharp.
            continue
        radius = _fit_run_radius(ring, run)
        if radius is None or radius > MAX_FILLET_RADIUS_MM:
            continue
        for vertex in run:
            radii[vertex] = radius
        for vertex in (run[0] - 1, (run[-1] + 1) % count):
            radii.setdefault(vertex % count, radius)
    return radii


def _fit_run_radius(ring: list[tuple[float, float]], run: list[int]) -> float | None:
    """Median circle radius over spread triples of an arc run."""
    samples = [ring[index] for index in run]
    if len(samples) < 3:
        return None
    radii: list[float] = []
    span = len(samples)
    for offset in range(0, span, max(1, span // 6)):
        a = samples[offset % span]
        b = samples[(offset + span // 3) % span]
        c = samples[(offset + 2 * span // 3) % span]
        radius = _circumradius(a, b, c)
        if radius is not None and 0 < radius <= MAX_FILLET_RADIUS_MM:
            radii.append(radius)
    if not radii:
        return None
    radii.sort()
    return radii[len(radii) // 2]


def _neighbour_run_radius(
    ring: list[tuple[float, float]],
    is_arc_vertex: list[bool],
    run_radius: dict[int, float],
    index: int,
) -> float | None:
    """Fallback lookup: walk outward along the boundary to find an arc run's radius."""
    count = len(ring)
    for direction in (1, -1):
        cursor = (index + direction) % count
        for _ in range(count):
            if is_arc_vertex[cursor]:
                return run_radius.get(cursor)
            cursor = (cursor + direction) % count
    return None


def _turn_directions(ring: list[tuple[float, float]]) -> list[int]:
    """Signed turn at each vertex: ``+1`` convex, ``-1`` concave (for either winding)."""
    count = len(ring)
    if count < 3:
        return [0] * count
    signed_area = 0.0
    for index in range(count):
        x1, y1 = ring[index]
        x2, y2 = ring[(index + 1) % count]
        signed_area += x1 * y2 - x2 * y1
    orientation = 1.0 if signed_area > 0 else -1.0
    directions: list[int] = []
    for index in range(count):
        prev_point = ring[(index - 1) % count]
        point = ring[index]
        next_point = ring[(index + 1) % count]
        v1 = (point[0] - prev_point[0], point[1] - prev_point[1])
        v2 = (next_point[0] - point[0], next_point[1] - point[1])
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        if abs(cross) < 1e-12:
            directions.append(0)
        else:
            directions.append(1 if cross * orientation > 0 else -1)
    return directions


def sharp_corners(
    polygon: BaseGeometry,
    *,
    min_corner_radius_mm: float = 0.4,
) -> list[tuple[tuple[float, float], float, float]]:
    """Convex corners whose fillet radius is below ``min_corner_radius_mm``.

    The comparison allows :data:`MEASUREMENT_TOLERANCE_MM` so a fillet that is exactly
    at the limit passes despite polygon discretization.
    """
    limit = min_corner_radius_mm - MEASUREMENT_TOLERANCE_MM
    return [entry for entry in corner_fillets(polygon) if entry[2] < limit]


# ---------------------------------------------------------------------------
# FR4 bridges
# ---------------------------------------------------------------------------


def _usable_polygon(geometry: BaseGeometry) -> Polygon | None:
    """``geometry`` as a single positive-area polygon, or ``None`` when it has no area."""
    polygon = _polygon_of(geometry)
    if polygon is None or polygon.area <= 0:
        return None
    return polygon


def bridge_gap(first: BaseGeometry, second: BaseGeometry) -> float | None:
    """Width of the FR4 rib between two routed openings, in mm.

    Returns the shortest distance between the two boundaries.  ``None`` means **there is no
    rib**: the openings overlap, or they touch within :data:`MEASUREMENT_TOLERANCE_MM`, so
    they route as one continuous void.  That is a design decision (one slot) rather than a
    fragile sliver of material, and the caller reports it as such — otherwise an
    intentionally merged opening would be flagged as a defect.

    A positive result slightly *under*-estimates the rib for curved boundaries, because
    the polygons are inscribed; callers compare against the rule with
    :data:`MEASUREMENT_TOLERANCE_MM` of slack for exactly that reason.
    """
    left = _usable_polygon(first)
    right = _usable_polygon(second)
    if left is None or right is None:
        return None
    if left.intersects(right):
        overlap = left.intersection(right)
        if overlap.is_empty or overlap.area <= _OVERLAP_AREA_MM2:
            # Contact along the boundary only: the two openings share a cut edge, so the
            # rib between them is exactly zero and there is nothing to protect.
            return None
    gap = float(left.distance(right))
    if gap <= MEASUREMENT_TOLERANCE_MM:
        return None
    return gap


def edge_gap(outline: BaseGeometry, cutout: BaseGeometry) -> float | None:
    """Material left between a routed opening and the panel's outer edge, in mm.

    The panel outline *contains* its openings, so containment — not intersection — is what
    separates "opening inside the panel" from "opening has broken through the rim".  The
    gap is the distance from the opening to the outline's outer ring; an opening that
    shares a boundary with the rim has a gap of zero, and one that crosses the rim returns
    ``None`` because there is no edge material left at all.
    """
    panel = _usable_polygon(outline)
    opening = _usable_polygon(cutout)
    if panel is None or opening is None:
        return None
    outside = opening.difference(panel)
    if not outside.is_empty and outside.area > _OVERLAP_AREA_MM2:
        # The opening crosses the rim: the panel edge is cut through.
        return None
    ring = LineString(panel.exterior.coords)
    return float(ring.distance(opening))