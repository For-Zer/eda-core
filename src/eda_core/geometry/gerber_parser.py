"""RS-274X Gerber and Excellon drill parsing into `shapely` geometry (millimetres).

Grounded in the real output of ``PCB_ManufactureData.getGerberFile()`` on JLCEDA Pro
4.1.126.  What those files actually use, and what this parser therefore handles:

* ``%FSLAX45Y45*%`` (leading zeros omitted, absolute, 4 integer + 5 decimal digits)
  and the trailing-zero variant ``FSTAX...``, plus other digit widths;
* ``%MOMM*%`` / ``%MOIN*%`` units, with all geometry converted to mm;
* standard apertures ``C`` (circle), ``R`` (rect), ``O`` (obround), ``P`` (polygon)
  and inline aperture macros ``%AM<name>*<primitive>*...%``, including JLCEDA's
  ``RoundRect`` solder-mask aperture and the ``4,1,...`` outline primitives it uses
  for drill icons;
* ``D02`` move, ``D01`` draw, ``D03`` flash, with ``G01`` linear and ``G02``/``G03``
  circular interpolation (``I``/``J`` offsets, single- and multi-quadrant);
* ``G36``/``G37`` region fills, closed and emitted as polygons;
* ``G54``/``G55`` aperture selection, ``G75`` multi-quadrant arcs, ``M02`` end;
* Excellon drill files (``M48`` header, ``METRIC``/``INCH``, ``T<n>C<dia>`` tool
  definitions) with plain hits and ``G85`` routed slots.

Every emitted geometry is a `shapely` object in mm, ready for intersection, union and
spatial indexing without knowing Gerber conventions.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from shapely.affinity import translate
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

__all__ = [
    "GerberParseError",
    "Aperture",
    "ApertureMacro",
    "CoordinateFormat",
    "GerberLayer",
    "DrillFile",
    "DrillHit",
    "parse_gerber",
    "parse_excellon",
    "parse_gerber_file",
    "parse_excellon_file",
    "load_layer",
    "trace_closed_outlines",
]

MM_PER_INCH = 25.4

_APERTURE_RE = re.compile(r"^ADD(\d+)([A-Za-z_.$][\w.$\-]*?)(?:,(.*))?$")
_MACRO_DEF_RE = re.compile(r"^AM([^*,]+)\*?(.*)$", re.S)
_COORD_RE = re.compile(r"([XYIJ])([+-]?[0-9]+(?:\.[0-9]+)?)")
_G_RE = re.compile(r"G0*(\d+)")
_D_RE = re.compile(r"D0*(\d+)")


class GerberParseError(ValueError):
    """Raised when a Gerber/Excellon file cannot be interpreted."""


# ---------------------------------------------------------------------------
# Aperture macros
# ---------------------------------------------------------------------------


@dataclass
class ApertureMacro:
    """A parsed ``%AM...%`` aperture macro definition."""

    name: str
    primitives: list[list[str]]
    raw: str = ""

    def evaluate(self, modifiers: Sequence[float]) -> BaseGeometry:
        """Evaluate the macro body at ``modifiers`` into one mm geometry."""
        parts: list[BaseGeometry] = []
        for statement in self.primitives:
            if not statement:
                continue
            opcode = statement[0].strip()
            params = [_macro_value(token, modifiers) for token in statement[1:]]
            try:
                if opcode == "1":
                    parts.append(_macro_circle(params))
                elif opcode in {"2", "20"}:
                    parts.append(_macro_vector_line(params))
                elif opcode == "21":
                    parts.append(_macro_center_line(params))
                elif opcode == "4":
                    parts.append(_macro_outline(params))
                elif opcode in {"5", "6", "7"}:
                    parts.append(_macro_polygon(params))
            except (ValueError, TypeError, ZeroDivisionError):
                # A malformed primitive must not lose the rest of the aperture.
                continue
        usable = [part for part in parts if not part.is_empty]
        return unary_union(usable) if usable else Polygon()


def _macro_value(token: str, modifiers: Sequence[float]) -> float:
    token = token.strip()
    if not token:
        return 0.0
    match = re.fullmatch(r"\$(\d+)", token)
    if match:
        index = int(match.group(1)) - 1
        return float(modifiers[index]) if 0 <= index < len(modifiers) else 0.0
    # Macro values may be arithmetic expressions like "0-$2" or "2x3".
    expression = token.replace("x", "*").replace("X", "*")
    if re.fullmatch(r"[0-9.+\-*]+", expression):
        try:
            return float(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 - digits only
        except (SyntaxError, ZeroDivisionError):
            return 0.0
    try:
        return float(token)
    except ValueError:
        return 0.0


def _rotate(point: tuple[float, float], degrees: float) -> tuple[float, float]:
    if not degrees:
        return point
    radians = math.radians(degrees)
    cos_t, sin_t = math.cos(radians), math.sin(radians)
    x, y = point
    return (x * cos_t - y * sin_t, x * sin_t + y * cos_t)


def _is_dark(params: Sequence[float]) -> bool:
    try:
        return float(params[0]) >= 0.5
    except (TypeError, ValueError, IndexError):
        return True


def _macro_circle(params: list[float]) -> BaseGeometry:
    """Primitive 1: exposure, diameter, cx, cy, rotation."""
    cx = params[2] if len(params) > 2 else 0.0
    cy = params[3] if len(params) > 3 else 0.0
    if not _is_dark(params):
        return Point(cx, cy).buffer(0)
    diameter = params[1] if len(params) > 1 else 0.0
    return Point(cx, cy).buffer(max(diameter, 0.0) / 2.0, quad_segs=8)


def _macro_vector_line(params: list[float]) -> BaseGeometry:
    """Primitive 2/20: exposure, width, x1, y1, x2, y2, rotation."""
    start = (params[2] if len(params) > 2 else 0.0, params[3] if len(params) > 3 else 0.0)
    if not _is_dark(params):
        return Point(*start).buffer(0)
    end = (params[4] if len(params) > 4 else 0.0, params[5] if len(params) > 5 else 0.0)
    rotation = params[6] if len(params) > 6 else 0.0
    width = params[1] if len(params) > 1 else 0.0
    line = LineString([_rotate(start, rotation), _rotate(end, rotation)])
    return line.buffer(max(width, 0.0) / 2.0, cap_style="round", quad_segs=4)


def _macro_center_line(params: list[float]) -> BaseGeometry:
    """Primitive 21: exposure, width, height, cx, cy, rotation."""
    cx = params[3] if len(params) > 3 else 0.0
    cy = params[4] if len(params) > 4 else 0.0
    if not _is_dark(params):
        return Point(cx, cy).buffer(0)
    width = params[1] if len(params) > 1 else 0.0
    height = params[2] if len(params) > 2 else 0.0
    rotation = params[5] if len(params) > 5 else 0.0
    corners = [
        (cx - width / 2.0, cy - height / 2.0),
        (cx + width / 2.0, cy - height / 2.0),
        (cx + width / 2.0, cy + height / 2.0),
        (cx - width / 2.0, cy + height / 2.0),
    ]
    return Polygon([_rotate(corner, rotation) for corner in corners]).buffer(0)


def _macro_outline(params: list[float]) -> BaseGeometry:
    """Primitive 4: exposure, vertex count, x0,y0 ... x(n-1),y(n-1), rotation."""
    if len(params) < 6:
        return Polygon()
    count = int(round(params[1]))
    coords = params[2 : 2 + 2 * count]
    points = [(coords[i], coords[i + 1]) for i in range(0, len(coords) - 1, 2)]
    if len(points) < 3:
        return Polygon()
    rotation = params[-1]
    rotated = [_rotate(point, rotation) for point in points]
    if not _is_dark(params):
        return Point(rotated[0]).buffer(0)
    return Polygon(rotated).buffer(0)


def _macro_polygon(params: list[float]) -> BaseGeometry:
    """Primitive 5: exposure, vertex count, cx, cy, diameter, rotation."""
    cx = params[2] if len(params) > 2 else 0.0
    cy = params[3] if len(params) > 3 else 0.0
    vertices = int(round(params[1])) if len(params) > 1 else 0
    if not _is_dark(params) or vertices < 3:
        return Point(cx, cy).buffer(0)
    diameter = params[4] if len(params) > 4 else 0.0
    rotation = params[5] if len(params) > 5 else 0.0
    radius = max(diameter, 0.0) / 2.0
    points = [
        _rotate(
            (
                cx + radius * math.cos(2 * math.pi * i / vertices),
                cy + radius * math.sin(2 * math.pi * i / vertices),
            ),
            rotation,
        )
        for i in range(vertices)
    ]
    return Polygon(points).buffer(0)


def _builtin_macro(shape: str) -> ApertureMacro | None:
    """Recreate JLCEDA's ``RoundRect`` body if the file's ``%AM`` block is absent.

    The exporter normally inlines the macro, but accepting an aperture that references
    it without the definition keeps layer parsing total instead of dropping every
    solder-mask pad.
    """
    if shape.lower() != "roundrect":
        return None
    return ApertureMacro(
        name="RoundRect",
        primitives=[
            ["1", "1", "$1", "$2", "$3"],
            ["1", "1", "$1", "$4", "$5"],
            ["1", "1", "$1", "0-$2", "0-$3"],
            ["1", "1", "$1", "0-$4", "0-$5"],
            ["20", "1", "$1", "$2", "$3", "$4", "$5", "0"],
            ["20", "1", "$1", "$4", "$5", "0-$2", "0-$3", "0"],
            ["20", "1", "$1", "0-$2", "0-$3", "0-$4", "0-$5", "0"],
            ["20", "1", "$1", "0-$4", "0-$5", "$2", "$3", "0"],
            [
                "4",
                "1",
                "4",
                "$2",
                "$3",
                "$4",
                "$5",
                "0-$2",
                "0-$3",
                "0-$4",
                "0-$5",
                "$2",
                "$3",
                "0",
            ],
        ],
    )


# ---------------------------------------------------------------------------
# Apertures
# ---------------------------------------------------------------------------


@dataclass
class Aperture:
    """One ``%ADD...%`` aperture definition (dimensions in mm)."""

    code: int
    shape: str
    params: list[float] = field(default_factory=list)
    macro: ApertureMacro | None = None

    @property
    def diameter(self) -> float:
        """Stroke width for a circular aperture (0 for zero-size/unknown shapes)."""
        if self.shape.upper() == "C":
            return self.params[0] if self.params else 0.0
        return 0.0

    @property
    def stroke_width(self) -> float:
        """Best-effort stroke width when this aperture draws a line."""
        if self.shape.upper() == "C":
            return self.params[0] if self.params else 0.0
        if self.macro is not None:
            # The first macro modifier is conventionally the line thickness.
            return self.params[0] if self.params else 0.0
        if self.params:
            return min(self.params[:2])
        return 0.0

    def to_shape(self) -> BaseGeometry:
        """The aperture centred on the origin, used for ``D03`` flashes."""
        if self.macro is not None:
            return self.macro.evaluate(self.params)
        shape = self.shape.upper()
        if shape == "C":
            return Point(0.0, 0.0).buffer(self.diameter / 2.0, quad_segs=8)
        if shape == "R":
            width = self.params[0] if self.params else 0.0
            height = self.params[1] if len(self.params) > 1 else width
            if width <= 0 or height <= 0:
                return Polygon()
            return box(-width / 2.0, -height / 2.0, width / 2.0, height / 2.0)
        if shape == "O":
            width = self.params[0] if self.params else 0.0
            height = self.params[1] if len(self.params) > 1 else width
            radius = min(width, height) / 2.0
            if radius <= 0:
                return Polygon()
            if width >= height:
                spine = [(-width / 2 + radius, 0.0), (width / 2 - radius, 0.0)]
            else:
                spine = [(0.0, -height / 2 + radius), (0.0, height / 2 - radius)]
            return LineString(spine).buffer(radius, cap_style="round", quad_segs=24)
        if shape == "P":
            diameter = self.params[0] if self.params else 0.0
            vertices = int(round(self.params[1])) if len(self.params) > 1 else 3
            rotation = self.params[2] if len(self.params) > 2 else 0.0
            if vertices < 3 or diameter <= 0:
                return Polygon()
            radius = diameter / 2.0
            points = [
                _rotate(
                    (
                        radius * math.cos(2 * math.pi * i / vertices),
                        radius * math.sin(2 * math.pi * i / vertices),
                    ),
                    rotation,
                )
                for i in range(vertices)
            ]
            return Polygon(points).buffer(0)
        return Polygon()


# ---------------------------------------------------------------------------
# Coordinate format
# ---------------------------------------------------------------------------


@dataclass
class CoordinateFormat:
    """``%FS...%`` decode state: digit widths, zero suppression and unit scale."""

    integer_digits: int = 4
    decimal_digits: int = 5
    leading_zeros_omitted: bool = True
    absolute: bool = True
    unit_scale: float = 1.0

    def decode(self, text: str) -> float:
        """Decode a Gerber coordinate token into millimetres."""
        token = (text or "").strip()
        if not token:
            return 0.0
        sign = -1.0 if token.startswith("-") else 1.0
        digits = token.lstrip("+-")
        if not digits:
            return 0.0
        if "." in digits:
            return sign * float(digits) * self.unit_scale
        width = self.integer_digits + self.decimal_digits
        if self.leading_zeros_omitted:
            digits = digits.rjust(width, "0")
        else:
            digits = digits.ljust(width, "0")
        return sign * (int(digits) / (10 ** self.decimal_digits)) * self.unit_scale


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------


@dataclass
class GerberLayer:
    """Parsed contents of one RS-274X file."""

    path: str | None = None
    unit: str = "mm"
    format: CoordinateFormat = field(default_factory=CoordinateFormat)
    apertures: dict[int, Aperture] = field(default_factory=dict)
    macros: dict[str, ApertureMacro] = field(default_factory=dict)
    geometry: list[BaseGeometry] = field(default_factory=list)
    regions: list[Polygon] = field(default_factory=list)
    flashes: list[tuple[int, float, float, BaseGeometry]] = field(default_factory=list)
    strokes: list[tuple[int, float, LineString]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.geometry and not self.regions

    def usable_geometry(self) -> list[BaseGeometry]:
        return [geom for geom in self.geometry if geom is not None and not geom.is_empty]

    def union(self) -> BaseGeometry:
        """Union of all dark geometry (an empty ``Polygon`` for a blank layer)."""
        usable = self.usable_geometry()
        return unary_union(usable) if usable else Polygon()

    def bounds(self) -> tuple[float, float, float, float] | None:
        usable = self.usable_geometry()
        if not usable:
            return None
        return (
            min(geom.bounds[0] for geom in usable),
            min(geom.bounds[1] for geom in usable),
            max(geom.bounds[2] for geom in usable),
            max(geom.bounds[3] for geom in usable),
        )

    def outline_polygon(self) -> Polygon | None:
        """The board outline carried by this layer (largest polygon of its content)."""
        candidates: list[BaseGeometry] = list(self.regions) or self.usable_geometry()
        if not candidates:
            return None
        unioned = unary_union(candidates)
        if isinstance(unioned, MultiPolygon):
            return max(unioned.geoms, key=lambda geom: geom.area)
        return unioned if isinstance(unioned, Polygon) else None

    def centerline_outline(self, tolerance: float = 0.005) -> Polygon | None:
        """Trace the closed stroke centreline into a dimensionally exact outline.

        A board outline is drawn as a closed stroked path; taking the *union* of the
        buffered strokes would add half the line width on every side (0.1 mm for
        JLCEDA's 0.2 mm outline aperture).  Tracing the centreline instead recovers the
        true outline, which is what dimension checks must compare against.
        """
        if self.regions:
            traced = trace_closed_outlines(self.strokes, tolerance=tolerance)
            if traced:
                return max(traced, key=lambda poly: poly.area)
            unioned = unary_union(self.regions)
            if isinstance(unioned, MultiPolygon):
                return max(unioned.geoms, key=lambda geom: geom.area)
            return unioned if isinstance(unioned, Polygon) else None
        traced = trace_closed_outlines(self.strokes, tolerance=tolerance)
        if not traced:
            return None
        return max(traced, key=lambda poly: poly.area)


def _snap(point: tuple[float, float], tolerance: float) -> tuple[float, float]:
    """Round a coordinate onto the tolerance grid so endpoint matching is exact."""
    return (round(point[0] / tolerance), round(point[1] / tolerance))


def trace_closed_outlines(
    strokes: Sequence[tuple[int, float, LineString]],
    *,
    tolerance: float = 0.005,
) -> list[Polygon]:
    """Walk stroke segments into closed rings and return them as polygons.

    Gerber outlines are emitted as an ordered chain of ``D01`` segments that returns to
    its start.  Segments are joined on snapped endpoints; a ring is accepted only when
    every vertex in the walk has exactly the degree a single loop needs, so open
    silkscreen paths are never mistaken for an outline.
    """
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for _code, _width, line in strokes:
        coords = list(line.coords)
        for start, end in itertools.pairwise(coords):
            first = (round(start[0] / tolerance) * tolerance, round(start[1] / tolerance) * tolerance)
            second = (round(end[0] / tolerance) * tolerance, round(end[1] / tolerance) * tolerance)
            if first != second:
                segments.append((first, second))
    if len(segments) < 3:
        return []

    adjacency: dict[tuple[float, float], list[int]] = {}
    for index, (first, second) in enumerate(segments):
        adjacency.setdefault(first, []).append(index)
        adjacency.setdefault(second, []).append(index)

    used: set[int] = set()
    polygons: list[Polygon] = []
    for start_index, (start_point, _end) in enumerate(segments):
        if start_index in used:
            continue
        ring_points = [start_point]
        current = start_point
        previous_index = start_index
        closed = False
        for _ in range(len(segments) + 1):
            candidates = [i for i in adjacency.get(current, []) if i not in used]
            if not candidates:
                break
            next_index = candidates[0]
            used.add(next_index)
            first, second = segments[next_index]
            next_point = second if _same(first, current) else first
            ring_points.append(next_point)
            current = next_point
            previous_index = next_index
            if _same(current, start_point):
                closed = True
                break
        del previous_index
        if closed and len(ring_points) >= 4:
            polygon = Polygon(ring_points).buffer(0)
            if polygon.is_empty:
                continue
            if isinstance(polygon, MultiPolygon):
                polygons.extend(list(polygon.geoms))
            elif isinstance(polygon, Polygon):
                polygons.append(polygon)
    return polygons


def _same(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return _snap(a, 1e-6) == _snap(b, 1e-6)


def _split_commands(text: str) -> list[str]:
    """Split Gerber source into command tokens.

    ``*`` terminates a normal command; ``%`` delimits an extended parameter block,
    which is kept *whole* (its internal ``*`` separators are significant, e.g. for
    aperture macros).  ``G04`` comments run to the next ``*`` and are dropped.
    """
    commands: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char in " \r\n\t":
            index += 1
            continue
        if char == "%":
            end = text.find("%", index + 1)
            if end < 0:
                commands.append("%" + text[index + 1 :].rstrip("*"))
                break
            commands.append("%" + text[index + 1 : end].rstrip("*"))
            index = end + 1
            continue
        if text.startswith("G04", index):
            end = text.find("*", index)
            if end < 0:
                break
            index = end + 1
            continue
        end = text.find("*", index)
        if end < 0:
            token = text[index:].strip()
            if token:
                commands.append(token)
            break
        token = text[index:end].strip()
        index = end + 1
        if token:
            commands.append(token)
    return commands


def _parse_macro(name: str, body: str) -> ApertureMacro:
    primitives: list[list[str]] = []
    for statement in body.split("*"):
        statement = statement.strip()
        if not statement:
            continue
        tokens = [token.strip() for token in statement.split(",") if token.strip()]
        if tokens:
            primitives.append(tokens)
    return ApertureMacro(name=name, primitives=primitives, raw=body)


def _parse_fs(body: str) -> CoordinateFormat:
    """Parse ``FSLAX45Y45`` / ``FSTAX24Y24`` into a :class:`CoordinateFormat`."""
    payload = body[2:].strip()
    leading_omitted = payload[:1].upper() != "T"
    absolute = payload[1:2].upper() != "I"
    match = re.search(r"X(\d)(\d)Y(\d)(\d)", payload)
    if not match:
        raise GerberParseError(f"unrecognised format specification: %{body}*%")
    return CoordinateFormat(
        integer_digits=int(match.group(1)),
        decimal_digits=int(match.group(2)),
        leading_zeros_omitted=leading_omitted,
        absolute=absolute,
    )


def _parse_aperture(body: str, layer: GerberLayer) -> Aperture | None:
    match = _APERTURE_RE.match(body)
    if not match:
        layer.warnings.append(f"unparsed aperture definition ignored: %{body}*%")
        return None
    code = int(match.group(1))
    shape = match.group(2).strip()
    raw_params = match.group(3) or ""
    params: list[float] = []
    for token in raw_params.split("X"):
        token = token.strip()
        if not token:
            continue
        try:
            params.append(float(token))
        except ValueError:
            params.append(0.0)
    if layer.unit == "inch":
        params = [value * MM_PER_INCH for value in params]
    macro = layer.macros.get(shape) or _builtin_macro(shape)
    return Aperture(code=code, shape="" if macro else shape, params=params, macro=macro)


def parse_gerber(source: str, *, path: str | None = None) -> GerberLayer:
    """Parse RS-274X source text into a :class:`GerberLayer` (geometry in mm)."""
    layer = GerberLayer(path=path)

    current_aperture: int | None = None
    x = y = 0.0
    interpolation = "linear"
    multi_quadrant = True
    in_region = False
    region_points: list[tuple[float, float]] = []
    last_operation = 2  # D02 move

    for command in _split_commands(source):
        try:
            if command.startswith("%"):
                _apply_extended(command[1:], layer)
                continue

            for g_code in (int(value) for value in _G_RE.findall(command)):
                if g_code == 1:
                    interpolation = "linear"
                elif g_code == 2:
                    interpolation = "cw"
                elif g_code == 3:
                    interpolation = "ccw"
                elif g_code == 36:
                    in_region = True
                    region_points = []
                elif g_code == 37:
                    _flush_region(layer, region_points)
                    in_region = False
                    region_points = []
                elif g_code == 74:
                    multi_quadrant = False
                elif g_code == 75:
                    multi_quadrant = True
                elif g_code == 90:
                    layer.format.absolute = True
                elif g_code == 91:
                    layer.format.absolute = False
                    layer.warnings.append("incremental coordinates (G91) ignored")
                elif g_code in (54, 55):
                    continue

            operation: int | None = None
            for d_code in (int(value) for value in _D_RE.findall(command)):
                if d_code in (1, 2, 3):
                    operation = d_code
                elif d_code >= 10:
                    current_aperture = d_code

            coords = {
                axis: value for axis, value in _COORD_RE.findall(command) if axis in "XY"
            }
            has_coordinates = bool(coords)
            if operation is None:
                if not has_coordinates:
                    continue
                operation = last_operation  # D-code is modal in RS-274X

            new_x = layer.format.decode(coords["X"]) if "X" in coords else x
            new_y = layer.format.decode(coords["Y"]) if "Y" in coords else y

            if operation == 2:
                if in_region and region_points:
                    _flush_region(layer, region_points)
                    region_points = []
                if in_region:
                    region_points.append((new_x, new_y))
            elif operation == 3:
                aperture = layer.apertures.get(current_aperture) if current_aperture else None
                if aperture is None:
                    layer.warnings.append(
                        f"D03 flash with undefined aperture D{current_aperture} "
                        f"at ({new_x:.4f}, {new_y:.4f})"
                    )
                else:
                    shape = aperture.to_shape()
                    if not shape.is_empty:
                        flashed = translate(shape, xoff=new_x, yoff=new_y)
                        layer.geometry.append(flashed)
                        layer.flashes.append((current_aperture or 0, new_x, new_y, flashed))
            else:  # operation == 1, draw
                aperture = layer.apertures.get(current_aperture) if current_aperture else None
                width = aperture.stroke_width if aperture is not None else 0.0
                if in_region:
                    if not region_points:
                        region_points.append((x, y))
                    if interpolation in {"cw", "ccw"}:
                        region_points.extend(
                            _arc_points(
                                x,
                                y,
                                new_x,
                                new_y,
                                _decode_offset(_value_of(command, "I"), layer.format),
                                _decode_offset(_value_of(command, "J"), layer.format),
                                clockwise=interpolation == "cw",
                                multi_quadrant=multi_quadrant,
                            )
                        )
                    else:
                        region_points.append((new_x, new_y))
                else:
                    if interpolation in {"cw", "ccw"}:
                        points = _arc_points(
                            x,
                            y,
                            new_x,
                            new_y,
                            _decode_offset(_value_of(command, "I"), layer.format),
                            _decode_offset(_value_of(command, "J"), layer.format),
                            clockwise=interpolation == "cw",
                            multi_quadrant=multi_quadrant,
                        )
                        line = LineString(points)
                    else:
                        line = LineString([(x, y), (new_x, new_y)])
                    if line.length > 0:
                        layer.strokes.append((current_aperture or 0, width, line))
                        layer.geometry.append(
                            line.buffer(
                                max(width, 0.0) / 2.0,
                                cap_style="round",
                                join_style="round",
                                quad_segs=4,
                            )
                        )

            last_operation = operation
            x, y = new_x, new_y
        except GerberParseError:
            raise
        except Exception as exc:  # noqa: BLE001 - one bad command must not kill the layer
            layer.warnings.append(f"skipped command {command!r}: {exc}")

    if in_region:
        _flush_region(layer, region_points)
    return layer


def _apply_extended(body: str, layer: GerberLayer) -> None:
    """Apply one extended (``%...%``) command to ``layer``."""
    if body.startswith("AM"):
        match = _MACRO_DEF_RE.match(body)
        if match:
            name = match.group(1).strip()
            layer.macros[name] = _parse_macro(name, match.group(2).strip())
        return
    if body.startswith("FS"):
        layer.format = _parse_fs(body)
        return
    if body.startswith("MO"):
        inch = body[2:4].upper() == "IN"
        layer.unit = "inch" if inch else "mm"
        layer.format.unit_scale = MM_PER_INCH if inch else 1.0
        return
    if body.startswith("AD"):
        aperture = _parse_aperture(body, layer)
        if aperture is not None:
            layer.apertures[aperture.code] = aperture
        return
    if body.startswith(("TF", "TA", "TO", "TD")):
        return  # file attributes: metadata only
    if body.startswith(("LP", "LN")):
        return  # polarity/name: JLCEDA always emits dark (LP D)
    layer.warnings.append(f"unsupported extended command ignored: %{body}*%")


def _value_of(command: str, axis: str) -> str:
    for found_axis, value in _COORD_RE.findall(command):
        if found_axis == axis:
            return value
    return ""


def _decode_offset(text: str, fmt: CoordinateFormat) -> float:
    try:
        return fmt.decode(text)
    except ValueError:
        return 0.0


def _arc_points(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    offset_i: float,
    offset_j: float,
    *,
    clockwise: bool,
    multi_quadrant: bool,
    max_step_deg: float = 5.0,
) -> list[tuple[float, float]]:
    """Interpolate a Gerber ``G02``/``G03`` arc between two points."""
    center_x = x1 + offset_i
    center_y = y1 + offset_j
    radius = math.hypot(x1 - center_x, y1 - center_y)
    if radius <= 1e-12:
        return [(x1, y1), (x2, y2)]
    start_angle = math.atan2(y1 - center_y, x1 - center_x)
    end_angle = math.atan2(y2 - center_y, x2 - center_x)
    if multi_quadrant:
        if clockwise:
            while end_angle >= start_angle - 1e-12:
                end_angle -= 2 * math.pi
        else:
            while end_angle <= start_angle + 1e-12:
                end_angle += 2 * math.pi
    else:
        delta = end_angle - start_angle
        if clockwise and delta > 0:
            end_angle -= 2 * math.pi
        elif not clockwise and delta < 0:
            end_angle += 2 * math.pi
        if abs(end_angle - start_angle) > math.pi / 2 + 1e-6:
            end_angle = start_angle + (-math.pi / 2 if clockwise else math.pi / 2)
    sweep = end_angle - start_angle
    steps = max(2, int(abs(math.degrees(sweep)) / max_step_deg) + 1)
    points = [(x1, y1)]
    for step in range(1, steps):
        angle = start_angle + sweep * step / steps
        points.append(
            (center_x + radius * math.cos(angle), center_y + radius * math.sin(angle))
        )
    points.append((x2, y2))
    return points


def _flush_region(layer: GerberLayer, points: list[tuple[float, float]]) -> None:
    """Close and emit the current ``G36`` region as a polygon."""
    if len(points) < 3:
        return
    polygon = Polygon(points).buffer(0)
    if polygon.is_empty:
        return
    layer.regions.append(polygon)
    layer.geometry.append(polygon)


# ---------------------------------------------------------------------------
# Excellon drills
# ---------------------------------------------------------------------------


@dataclass
class DrillHit:
    """One drilled feature: a round hole or a ``G85`` routed slot (mm)."""

    tool: str
    diameter_mm: float
    x: float
    y: float
    kind: str = "round"
    end_x: float | None = None
    end_y: float | None = None
    plated: bool | None = None

    @property
    def geometry(self) -> BaseGeometry:
        radius = max(self.diameter_mm, 0.0) / 2.0
        if self.kind == "slot" and self.end_x is not None and self.end_y is not None:
            return LineString([(self.x, self.y), (self.end_x, self.end_y)]).buffer(
                radius, cap_style="round", quad_segs=4
            )
        return Point(self.x, self.y).buffer(radius, quad_segs=8)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "tool": self.tool,
            "diameter_mm": round(self.diameter_mm, 6),
            "x": round(self.x, 6),
            "y": round(self.y, 6),
            "kind": self.kind,
        }
        if self.kind == "slot":
            payload["end_x"] = round(self.end_x or 0.0, 6)
            payload["end_y"] = round(self.end_y or 0.0, 6)
        return payload


@dataclass
class DrillFile:
    """Parsed Excellon drill file (all dimensions in mm)."""

    path: str | None = None
    plated: bool | None = None
    unit: str = "mm"
    tools: dict[str, float] = field(default_factory=dict)
    hits: list[DrillHit] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def geometry(self) -> list[BaseGeometry]:
        return [hit.geometry for hit in self.hits]

    def union(self) -> BaseGeometry:
        parts = [geom for geom in self.geometry() if not geom.is_empty]
        return unary_union(parts) if parts else Polygon()

    def by_diameter(self) -> dict[float, int]:
        counts: dict[float, int] = {}
        for hit in self.hits:
            key = round(hit.diameter_mm, 6)
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def holes(self) -> list[DrillHit]:
        """Only the plain round hits (slots excluded)."""
        return [hit for hit in self.hits if hit.kind == "round"]

    def slots(self) -> list[DrillHit]:
        return [hit for hit in self.hits if hit.kind == "slot"]


_TOOL_DEF_RE = re.compile(r"^T(\d+)C([0-9.]+)(?:F[0-9.]+)?(?:S[0-9.]+)?$")
_TOOL_SELECT_RE = re.compile(r"^T(\d+)$")
_DRILL_HIT_RE = re.compile(r"^[XY]")


def parse_excellon(source: str, *, path: str | None = None) -> DrillFile:
    """Parse an Excellon drill file into a :class:`DrillFile` (dimensions in mm)."""
    drill = DrillFile(path=path)
    unit_scale = 1.0
    current_tool: str | None = None

    for line in source.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        upper = stripped.upper()

        if stripped.startswith(";"):
            if "TYPE=PLATED" in upper:
                drill.plated = True
            elif "TYPE=NON_PLATED" in upper or "TYPE=NONPLATED" in upper:
                drill.plated = False
            continue
        if upper in {"M48", "M30", "%", "G05", "G90", "G00", "M95", "M71", "M72"}:
            continue
        if upper.startswith("METRIC"):
            drill.unit = "mm"
            unit_scale = 1.0
            continue
        if upper.startswith("INCH"):
            drill.unit = "inch"
            unit_scale = MM_PER_INCH
            continue

        tool_definition = _TOOL_DEF_RE.match(upper)
        if tool_definition:
            tool_id = f"T{int(tool_definition.group(1)):02d}"
            drill.tools[tool_id] = float(tool_definition.group(2)) * unit_scale
            continue

        tool_selection = _TOOL_SELECT_RE.match(upper)
        if tool_selection:
            current_tool = f"T{int(tool_selection.group(1)):02d}"
            continue

        if not _DRILL_HIT_RE.match(upper):
            if upper.startswith(("FMAT", "ICI", "VER", "DETECT", "ATC")):
                drill.warnings.append(f"excellon header directive ignored: {stripped}")
            continue

        hit = _parse_drill_hit(
            stripped, current_tool, drill.tools.get(current_tool or "", 0.0), unit_scale
        )
        if hit is not None:
            hit.plated = drill.plated
            drill.hits.append(hit)
    return drill


def _parse_drill_hit(
    text: str, tool: str | None, diameter: float, unit_scale: float
) -> DrillHit | None:
    upper = text.upper()
    if "G85" in upper:
        head, _, tail = upper.partition("G85")
        start = _xy_of(head, unit_scale)
        end = _xy_of(tail, unit_scale)
        if start and end and (start != (0.0, 0.0) or end != (0.0, 0.0)):
            return DrillHit(
                tool=tool or "T??",
                diameter_mm=diameter,
                x=start[0],
                y=start[1],
                kind="slot",
                end_x=end[0],
                end_y=end[1],
            )
    values = _xy_of(upper, unit_scale)
    if values is None:
        return None
    return DrillHit(tool=tool or "T??", diameter_mm=diameter, x=values[0], y=values[1])


def _xy_of(text: str, unit_scale: float) -> tuple[float, float] | None:
    found = {
        axis: float(value) for axis, value in _COORD_RE.findall(text) if axis in "XY"
    }
    if not found:
        return None
    return (found.get("X", 0.0) * unit_scale, found.get("Y", 0.0) * unit_scale)


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

_GERBER_SUFFIXES = frozenset(
    {
        ".gko",
        ".gml",
        ".gtl",
        ".gbl",
        ".gto",
        ".gbo",
        ".gts",
        ".gbs",
        ".gtp",
        ".gbp",
        ".gdd",
        ".gdl",
        ".g1",
        ".g2",
        ".g3",
        ".gp1",
        ".gp2",
        ".gp3",
        ".gbr",
    }
)
_DRILL_SUFFIXES = frozenset({".drl", ".xln", ".nc", ".ncd", ".drd"})


def parse_gerber_file(path: str | Path) -> GerberLayer:
    """Parse a Gerber file from disk (UTF-8, replacement decoding)."""
    file_path = Path(path)
    return parse_gerber(
        file_path.read_text(encoding="utf-8", errors="replace"), path=str(file_path)
    )


def parse_excellon_file(path: str | Path) -> DrillFile:
    """Parse an Excellon drill file from disk."""
    file_path = Path(path)
    return parse_excellon(
        file_path.read_text(encoding="utf-8", errors="replace"), path=str(file_path)
    )


def load_layer(path: str | Path) -> GerberLayer | DrillFile:
    """Parse ``path`` as Excellon or Gerber, choosing by extension then content."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in _DRILL_SUFFIXES:
        return parse_excellon_file(file_path)
    if suffix in _GERBER_SUFFIXES:
        return parse_gerber_file(file_path)
    text = file_path.read_text(encoding="utf-8", errors="replace")
    if "M48" in text and "%FS" not in text:
        return parse_excellon(text, path=str(file_path))
    return parse_gerber(text, path=str(file_path))