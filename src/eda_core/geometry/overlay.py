"""Panel/board overlay rendering and FR4 panel DFM checks.

Two jobs, both aimed at ``#2 fr4-panel-agent``'s acceptance criteria:

* **Overlay verification** — render the main board and the generated panel on top of
  each other as a high-resolution PNG and measure how far every panel opening's centre
  strays from the matching hole centre on the board.  Acceptance requires the maximum
  deviation to stay within 0.05 mm, so the matching is nearest-centre with a bounded
  search radius and unmatched holes are reported rather than silently dropped.
* **Panel DFM** — check that a routing bit can actually make the panel: every cutout
  needs a millable fillet at its inner corners (JLC requires >= 0.4 mm) and every slot
  must be wide enough to route (>= 0.8 mm by default).

The DFM checks are geometric approximations, not a substitute for the fab's own
CAM review.  The slot-width test is a morphological opening at the minimum width,
which is the standard way to prove a passage exists everywhere; the corner test
separates real sharp corners from discretized fillet arcs by examining adjacent edge
lengths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # headless rendering: never require a display

from matplotlib import font_manager as _font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon as MplPolygon  # noqa: E402
from shapely.geometry import LineString, MultiPolygon, Point, Polygon  # noqa: E402
from shapely.geometry.base import BaseGeometry  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from .gerber_parser import DrillFile, DrillHit, GerberLayer  # noqa: E402
from .dfm import (  # noqa: E402
    BRIDGE_WARNING_MM,
    MEASUREMENT_TOLERANCE_MM,
    MIN_CUTOUT_BRIDGE_MM,
    MIN_EDGE_BRIDGE_MM,
    bridge_gap,
    edge_gap,
    minimum_slot_width,
    sharp_corners,
)

__all__ = [
    "DfmIssue",
    "HoleFeature",
    "HoleMatch",
    "HoleMatchReport",
    "OverlayResult",
    "BoardGeometry",
    "PanelGeometry",
    "board_geometry_from_layers",
    "panel_geometry_from_layers",
    "holes_from_drills",
    "match_hole_centers",
    "render_overlay_png",
    "check_panel_dfm",
    "minimum_slot_width",
    "bridge_gap",
    "edge_gap",
    "MIN_CUTOUT_BRIDGE_MM",
    "BRIDGE_WARNING_MM",
    "MIN_EDGE_BRIDGE_MM",
    "CJK_FONT_CANDIDATES",
    "configure_cjk_fonts",
]

DEFAULT_SEARCH_RADIUS_MM = 2.0

#: Fonts tried in order for panel/board titles and labels.
#:
#: Titles are user-facing and often Chinese (project names, panel labels), while
#: Matplotlib's default DejaVu Sans has no CJK glyphs — Chinese text renders as empty
#: "tofu" boxes and every glyph emits a UserWarning.  These are the families present on
#: the verified Windows host (Microsoft YaHei, SimHei), followed by the common Linux/macOS
#: CJK families, and finally DejaVu Sans so the list always resolves to *something*.
CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "PingFang SC",
    "Heiti SC",
    "Arial Unicode MS",
    "DejaVu Sans",
)

_cjk_fonts_configured = False
_cjk_font_families: list[str] = []


def configure_cjk_fonts(
    *, force: bool = False, candidates: Sequence[str] | None = None
) -> list[str]:
    """Install a CJK-capable font fallback chain for all Matplotlib figures.

    Idempotent and side-effect-scoped: it only touches the font-family list and
    ``axes.unicode_minus``, which affects this process's figures and nothing on disk.

    ``axes.unicode_minus`` must be disabled alongside the font change: with a CJK font
    as the primary family, the Unicode minus sign (U+2212) used for negative tick labels
    is missing from the font and renders as a box.  Matplotlib's documented fix is to
    fall back to ASCII hyphen-minus, which every font has.

    Returns the configured family list (primary first).  Repeat calls return the chain
    installed last, so a caller that already customised it sees the effective value.
    """
    global _cjk_fonts_configured, _cjk_font_families
    # Re-apply when something else has since rewritten the font list: a cached "already
    # configured" flag alone would then leave CJK titles rendering as tofu boxes.
    drifted = list(plt.rcParams.get("font.sans-serif", [])) != list(_cjk_font_families)
    if _cjk_fonts_configured and not force and not drifted:
        return list(_cjk_font_families)

    families = list(candidates or CJK_FONT_CANDIDATES)
    try:
        installed = {font.name for font in _font_manager.fontManager.ttflist}
    except Exception:  # noqa: BLE001 - font discovery must never break rendering
        installed = set()
    # Keep the caller's order; only drop names that are certainly absent.  If none of
    # the candidates is installed, keep the last one (a generic fallback) so the list
    # is never empty — Matplotlib would otherwise fail to resolve a family.
    available = [name for name in families if name in installed] or families[-1:]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = available
    plt.rcParams["axes.unicode_minus"] = False
    _cjk_fonts_configured = True
    _cjk_font_families = available
    return list(available)


# ---------------------------------------------------------------------------
# Geometry containers
# ---------------------------------------------------------------------------


@dataclass
class HoleFeature:
    """One opening that a panel must reproduce: its centre and size in mm."""

    x: float
    y: float
    diameter_mm: float
    kind: str = "round"  # "round" | "slot"
    source: str = ""

    @property
    def center(self) -> tuple[float, float]:
        return (self.x, self.y)

    @property
    def radius(self) -> float:
        return self.diameter_mm / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": round(self.x, 6),
            "y": round(self.y, 6),
            "diameter_mm": round(self.diameter_mm, 6),
            "kind": self.kind,
        }


@dataclass
class BoardGeometry:
    """Everything the overlay needs to know about the main board."""

    name: str = "board"
    outline: BaseGeometry | None = None
    pads: list[BaseGeometry] = field(default_factory=list)
    holes: list[HoleFeature] = field(default_factory=list)
    silkscreen: list[BaseGeometry] = field(default_factory=list)

    def bounds(self) -> tuple[float, float, float, float] | None:
        parts = [geom for geom in [self.outline, *self.pads, *self.silkscreen] if geom is not None]
        parts = [geom for geom in parts if not geom.is_empty]
        if not parts:
            return None
        return (
            min(geom.bounds[0] for geom in parts),
            min(geom.bounds[1] for geom in parts),
            max(geom.bounds[2] for geom in parts),
            max(geom.bounds[3] for geom in parts),
        )


@dataclass
class PanelGeometry:
    """Everything the overlay needs to know about the generated panel."""

    name: str = "panel"
    outline: BaseGeometry | None = None
    cutouts: list[BaseGeometry] = field(default_factory=list)
    holes: list[HoleFeature] = field(default_factory=list)
    silkscreen: list[BaseGeometry] = field(default_factory=list)

    def hole_polygons(self) -> list[BaseGeometry]:
        """Cutouts expressed as polygons (for rendering and DFM)."""
        out: list[BaseGeometry] = []
        for cutout in self.cutouts:
            if cutout is not None and not cutout.is_empty:
                out.append(cutout)
        return out

    def bounds(self) -> tuple[float, float, float, float] | None:
        parts = [geom for geom in [self.outline, *self.cutouts, *self.silkscreen] if geom is not None]
        parts = [geom for geom in parts if not geom.is_empty]
        if not parts:
            return None
        return (
            min(geom.bounds[0] for geom in parts),
            min(geom.bounds[1] for geom in parts),
            max(geom.bounds[2] for geom in parts),
            max(geom.bounds[3] for geom in parts),
        )


def holes_from_drills(
    drills: DrillFile | Sequence[DrillHit], *, source: str = "drill"
) -> list[HoleFeature]:
    """Convert drill hits into :class:`HoleFeature` entries."""
    hits = list(drills.hits) if isinstance(drills, DrillFile) else list(drills)
    features: list[HoleFeature] = []
    for hit in hits:
        features.append(
            HoleFeature(
                x=hit.x,
                y=hit.y,
                diameter_mm=hit.diameter_mm,
                kind=hit.kind,
                source=source,
            )
        )
    return features


def _circular_holes_from_layer(layer: GerberLayer) -> list[HoleFeature]:
    """Round openings *flashed* directly on an outline layer (``D03`` apertures).

    JLCEDA writes board cutouts on ``.GKO`` as stroked closed rings rather than flashes,
    so mechanical holes normally come from the drill files (see
    :func:`holes_from_drills`).  This helper only covers the flashed-aperture style that
    other exporters use; stroked geometry is left to the drill layer so the same hole is
    never counted twice.
    """
    features: list[HoleFeature] = []
    for code, x, y, geometry in layer.flashes:
        aperture = layer.apertures.get(code)
        diameter = aperture.diameter if aperture is not None else 0.0
        if diameter <= 0:
            bounds = geometry.bounds
            diameter = min(bounds[2] - bounds[0], bounds[3] - bounds[1])
        if diameter > 0:
            features.append(
                HoleFeature(x=x, y=y, diameter_mm=diameter, kind="round", source="flash")
            )
    return features


def board_geometry_from_layers(
    outline_layer: GerberLayer | None,
    *,
    top: GerberLayer | None = None,
    bottom: GerberLayer | None = None,
    drills: DrillFile | None = None,
    silkscreen: GerberLayer | None = None,
    name: str = "board",
) -> BoardGeometry:
    """Assemble a :class:`BoardGeometry` from parsed Gerber layers."""
    outline = _outline_of(outline_layer) if outline_layer is not None else None
    pads: list[BaseGeometry] = []
    for layer in (top, bottom):
        if layer is None:
            continue
        pads.extend(geom for _code, _x, _y, geom in layer.flashes if not geom.is_empty)
    holes: list[HoleFeature] = []
    if drills is not None:
        holes.extend(holes_from_drills(drills))
    if outline_layer is not None:
        holes.extend(_circular_holes_from_layer(outline_layer))
    silk = []
    if silkscreen is not None:
        silk = [geom for geom in silkscreen.usable_geometry()]
    return BoardGeometry(name=name, outline=outline, pads=pads, holes=holes, silkscreen=silk)


def panel_geometry_from_layers(
    outline_layer: GerberLayer | None,
    *,
    drills: DrillFile | None = None,
    silkscreen: GerberLayer | None = None,
    name: str = "panel",
) -> PanelGeometry:
    """Assemble a :class:`PanelGeometry` from parsed Gerber layers.

    Everything on the panel outline layer that is *not* the outer boundary is an
    opening: flash holes and ``G36`` regions (rounded-rectangle slots) are cutouts.
    """
    outline = _outline_of(outline_layer) if outline_layer is not None else None
    cutouts: list[BaseGeometry] = []
    holes: list[HoleFeature] = []
    if outline_layer is not None:
        outer = outline
        for _code, x, y, geometry in outline_layer.flashes:
            if _is_outer_boundary(geometry, outer):
                continue
            cutouts.append(geometry)
            holes.append(
                HoleFeature(
                    x=x,
                    y=y,
                    diameter_mm=_short_side(geometry),
                    kind="round",
                    source="flash",
                )
            )
        for region in outline_layer.regions:
            if _is_outer_boundary(region, outer):
                continue
            cutouts.append(region)
            centroid = region.centroid
            holes.append(
                HoleFeature(
                    x=centroid.x,
                    y=centroid.y,
                    diameter_mm=_short_side(region),
                    kind="round",
                    source="region",
                )
            )
    if drills is not None:
        holes.extend(holes_from_drills(drills))
        cutouts.extend(hit.geometry for hit in drills.hits if hit.kind == "slot")
    silk = []
    if silkscreen is not None:
        silk = [geom for geom in silkscreen.usable_geometry()]
    return PanelGeometry(name=name, outline=outline, cutouts=cutouts, holes=holes, silkscreen=silk)


def _outline_of(layer: GerberLayer) -> BaseGeometry | None:
    """Prefer the traced centreline outline, falling back to the buffered union."""
    traced = layer.centerline_outline()
    if traced is not None and not traced.is_empty:
        return traced
    return layer.outline_polygon()


def _is_outer_boundary(geometry: BaseGeometry, outline: BaseGeometry | None) -> bool:
    if outline is None or geometry.is_empty or outline.is_empty:
        return False
    area = geometry.area
    if area <= 0 or outline.area <= 0:
        return False
    # The outer boundary repeated as a stroke/region can be as large as the outline.
    return area >= 0.8 * outline.area


def _short_side(geometry: BaseGeometry) -> float:
    """A round-opening diameter estimate: the shorter side of the bounding box."""
    minx, miny, maxx, maxy = geometry.bounds
    return min(maxx - minx, maxy - miny)


# ---------------------------------------------------------------------------
# Hole-centre matching
# ---------------------------------------------------------------------------


@dataclass
class HoleMatch:
    """A board hole paired with a panel opening."""

    board: HoleFeature
    panel: HoleFeature
    error_mm: float

    @property
    def diameter_error_mm(self) -> float:
        return abs(self.board.diameter_mm - self.panel.diameter_mm)

    def to_dict(self) -> dict[str, Any]:
        return {
            "board": self.board.to_dict(),
            "panel": self.panel.to_dict(),
            "error_mm": round(self.error_mm, 6),
            "diameter_error_mm": round(self.diameter_error_mm, 6),
        }


@dataclass
class HoleMatchReport:
    """Result of matching panel openings to board holes by centre distance."""

    matches: list[HoleMatch] = field(default_factory=list)
    unmatched_board: list[HoleFeature] = field(default_factory=list)
    unmatched_panel: list[HoleFeature] = field(default_factory=list)
    search_radius_mm: float = DEFAULT_SEARCH_RADIUS_MM

    @property
    def max_center_error_mm(self) -> float:
        if not self.matches:
            return 0.0
        return max(match.error_mm for match in self.matches)

    @property
    def mean_center_error_mm(self) -> float:
        if not self.matches:
            return 0.0
        return sum(match.error_mm for match in self.matches) / len(self.matches)

    @property
    def max_diameter_error_mm(self) -> float:
        if not self.matches:
            return 0.0
        return max(match.diameter_error_mm for match in self.matches)

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_count": len(self.matches),
            "max_center_error_mm": round(self.max_center_error_mm, 6),
            "mean_center_error_mm": round(self.mean_center_error_mm, 6),
            "max_diameter_error_mm": round(self.max_diameter_error_mm, 6),
            "search_radius_mm": self.search_radius_mm,
            "matches": [match.to_dict() for match in self.matches],
            "unmatched_board": [hole.to_dict() for hole in self.unmatched_board],
            "unmatched_panel": [hole.to_dict() for hole in self.unmatched_panel],
        }


def match_hole_centers(
    board_holes: Sequence[HoleFeature],
    panel_holes: Sequence[HoleFeature],
    *,
    search_radius_mm: float = DEFAULT_SEARCH_RADIUS_MM,
) -> HoleMatchReport:
    """Pair each board hole with its nearest unused panel opening.

    Greedy nearest-centre assignment restricted to ``search_radius_mm``.  A board hole
    with no panel opening inside the radius lands in ``unmatched_board`` (a missing
    cutout) and a panel opening with no board hole lands in ``unmatched_panel`` (a
    spurious cutout) — both are real defects that a bare "max error" number would hide.
    """
    remaining = [hole for hole in panel_holes]
    matches: list[HoleMatch] = []
    unmatched_board: list[HoleFeature] = []

    for board_hole in board_holes:
        best_index = -1
        best_error = math.inf
        for index, panel_hole in enumerate(remaining):
            error = math.dist(board_hole.center, panel_hole.center)
            if error < best_error:
                best_error = error
                best_index = index
        if best_index >= 0 and best_error <= search_radius_mm:
            matches.append(
                HoleMatch(board=board_hole, panel=remaining.pop(best_index), error_mm=best_error)
            )
        else:
            unmatched_board.append(board_hole)

    return HoleMatchReport(
        matches=matches,
        unmatched_board=unmatched_board,
        unmatched_panel=remaining,
        search_radius_mm=search_radius_mm,
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


@dataclass
class OverlayResult:
    """Outcome of :func:`render_overlay_png`."""

    output_png: str
    dpi: int
    hole_matching: HoleMatchReport
    board_bounds: tuple[float, float, float, float] | None
    panel_bounds: tuple[float, float, float, float] | None
    board_hole_count: int
    panel_hole_count: int

    @property
    def max_center_error_mm(self) -> float:
        return self.hole_matching.max_center_error_mm

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_png": self.output_png,
            "dpi": self.dpi,
            "max_center_error_mm": round(self.max_center_error_mm, 6),
            "mean_center_error_mm": round(self.hole_matching.mean_center_error_mm, 6),
            "board_hole_count": self.board_hole_count,
            "panel_hole_count": self.panel_hole_count,
            "board_bounds": [round(value, 4) for value in self.board_bounds]
            if self.board_bounds
            else None,
            "panel_bounds": [round(value, 4) for value in self.panel_bounds]
            if self.panel_bounds
            else None,
            "hole_matching": self.hole_matching.to_dict(),
        }


def render_overlay_png(
    board_geoms: BoardGeometry | Mapping[str, Any] | BaseGeometry | Sequence[BaseGeometry],
    panel_geoms: PanelGeometry | Mapping[str, Any] | BaseGeometry | Sequence[BaseGeometry],
    output_png: str | Path,
    dpi: int = 200,
    *,
    title: str | None = None,
    search_radius_mm: float = DEFAULT_SEARCH_RADIUS_MM,
) -> OverlayResult:
    """Render the board/panel overlay to ``output_png`` and measure hole deviation.

    ``board_geoms`` / ``panel_geoms`` accept a :class:`BoardGeometry` /
    :class:`PanelGeometry`, a mapping with those fields, or plain shapely geometry — the last is rendered as a single outline for quick visual checks.

    The image draws the board outline and pads in blue, the panel outline and openings
    in orange, matched hole centres with a deviation tick, and a legend plus the
    measured maximum error in the title area.
    """
    board = _coerce_board(board_geoms)
    panel = _coerce_panel(panel_geoms)

    # Titles and labels are Chinese on real projects; install the CJK fallback chain so
    # they render as text instead of tofu boxes (and stop the per-glyph warnings).
    configure_cjk_fonts()

    matching = match_hole_centers(
        board.holes, panel.holes, search_radius_mm=search_radius_mm
    )

    bounds = _combine_bounds(board.bounds(), panel.bounds())
    if bounds is None:
        bounds = (0.0, 0.0, 10.0, 10.0)
    minx, miny, maxx, maxy = _padded(bounds)

    width_mm = max(maxx - minx, 1e-6)
    height_mm = max(maxy - miny, 1e-6)
    figure_width = 8.0
    figure_height = max(3.0, figure_width * height_mm / width_mm)

    fig, ax = plt.subplots(figsize=(figure_width, figure_height), dpi=dpi)
    ax.set_aspect("equal")
    ax.set_facecolor("#101418")
    fig.patch.set_facecolor("#0b0e11")

    _draw_geometry(ax, board.outline, facecolor="none", edgecolor="#4da3ff", linewidth=1.8)
    _draw_geometry(
        ax,
        panel.outline,
        facecolor="none",
        edgecolor="#ff9d3c",
        linewidth=1.8,
        linestyle="--",
    )
    for pad in board.pads:
        _draw_geometry(ax, pad, facecolor="#2d6fb8", edgecolor="#6fb2ff", linewidth=0.4, alpha=0.8)
    for silk in board.silkscreen:
        _draw_geometry(ax, silk, facecolor="none", edgecolor="#93c5fd", linewidth=0.4, alpha=0.5)
    for cutout in panel.cutouts:
        _draw_geometry(
            ax, cutout, facecolor="#7a3d0a", edgecolor="#ffb35c", linewidth=1.0, alpha=0.8
        )
    for silk in panel.silkscreen:
        _draw_geometry(ax, silk, facecolor="none", edgecolor="#ffcf9a", linewidth=0.4, alpha=0.5)

    for match in matching.matches:
        board_x, board_y = match.board.center
        panel_x, panel_y = match.panel.center
        ax.plot([board_x, panel_x], [board_y, panel_y], color="#ff4d6d", linewidth=0.9, alpha=0.9)
        ax.add_patch(Circle((board_x, board_y), match.board.radius, fill=False,
                            edgecolor="#ff4d6d", linewidth=0.6))
        ax.add_patch(Circle((panel_x, panel_y), 0.12, color="#ffd166", zorder=5))
    for hole in matching.unmatched_board:
        ax.add_patch(
            Circle((hole.x, hole.y), max(hole.radius, 0.2), fill=False,
                   edgecolor="#ff2d55", linewidth=1.0, linestyle=":")
        )

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_xlabel("X (mm)", color="#c8d4e0")
    ax.set_ylabel("Y (mm)", color="#c8d4e0")
    ax.tick_params(colors="#8fa3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#33414f")
    ax.grid(color="#22303c", linewidth=0.4, alpha=0.6)

    headline = title or "Board / panel overlay"
    error_mm = matching.max_center_error_mm
    ax.set_title(
        f"{headline}  |  max hole-centre error = {error_mm:.4f} mm  "
        f"({len(matching.matches)} matched, {len(matching.unmatched_board)} unmatched)",
        color="#e6edf3",
        fontsize=10,
        pad=10,
    )

    output_path = Path(output_png)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)

    return OverlayResult(
        output_png=str(output_path),
        dpi=dpi,
        hole_matching=matching,
        board_bounds=board.bounds(),
        panel_bounds=panel.bounds(),
        board_hole_count=len(board.holes),
        panel_hole_count=len(panel.holes),
    )


def _combine_bounds(
    first: tuple[float, float, float, float] | None,
    second: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    if first is None:
        return second
    if second is None:
        return first
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )


def _padded(bounds: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = bounds
    span = max(maxx - minx, maxy - miny, 1.0)
    pad = span * 0.04
    return (minx - pad, miny - pad, maxx + pad, maxy + pad)


def _draw_geometry(
    ax: Any,
    geometry: BaseGeometry | None,
    *,
    facecolor: str,
    edgecolor: str,
    linewidth: float,
    alpha: float = 1.0,
    linestyle: str = "solid",
) -> None:
    """Draw any shapely geometry collection as matplotlib patches."""
    if geometry is None or geometry.is_empty:
        return
    polygons: list[Polygon] = []
    lines: list[LineString] = []
    points: list[Point] = []
    _collect(geometry, polygons, lines, points)

    for polygon in polygons:
        exterior = list(polygon.exterior.coords)
        ax.add_patch(
            MplPolygon(
                exterior,
                closed=True,
                facecolor=facecolor if facecolor != "none" else "none",
                edgecolor=edgecolor,
                linewidth=linewidth,
                alpha=alpha,
                linestyle=linestyle,
            )
        )
        for ring in polygon.interiors:
            ax.add_patch(
                MplPolygon(
                    list(ring.coords),
                    closed=True,
                    facecolor="none",
                    edgecolor=edgecolor,
                    linewidth=linewidth * 0.7,
                    alpha=alpha,
                    linestyle=linestyle,
                )
            )
    for line in lines:
        coords = list(line.coords)
        ax.plot(
            [coord[0] for coord in coords],
            [coord[1] for coord in coords],
            color=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
            linestyle=linestyle,
        )
    for point in points:
        ax.add_patch(
            Circle(
                (point.x, point.y),
                max(linewidth * 0.6, 0.05),
                facecolor=facecolor if facecolor != "none" else edgecolor,
                edgecolor=edgecolor,
                alpha=alpha,
            )
        )


def _collect(
    geometry: BaseGeometry,
    polygons: list[Polygon],
    lines: list[LineString],
    points: list[Point],
) -> None:
    if geometry.is_empty:
        return
    if isinstance(geometry, Polygon):
        polygons.append(geometry)
    elif isinstance(geometry, MultiPolygon):
        for part in geometry.geoms:
            _collect(part, polygons, lines, points)
    elif isinstance(geometry, LineString):
        lines.append(geometry)
    elif isinstance(geometry, Point):
        points.append(geometry)
    else:
        for part in getattr(geometry, "geoms", []):
            _collect(part, polygons, lines, points)


def _coerce_board(
    source: BoardGeometry | Mapping[str, Any] | BaseGeometry | Sequence[BaseGeometry],
) -> BoardGeometry:
    if isinstance(source, BoardGeometry):
        return source
    if isinstance(source, Mapping):
        return BoardGeometry(
            name=str(source.get("name", "board")),
            outline=source.get("outline"),
            pads=list(source.get("pads") or []),
            holes=list(source.get("holes") or []),
            silkscreen=list(source.get("silkscreen") or []),
        )
    if isinstance(source, BaseGeometry):
        return BoardGeometry(outline=source)
    return BoardGeometry(outline=unary_union(list(source)) if source else None)


def _coerce_panel(
    source: PanelGeometry | Mapping[str, Any] | BaseGeometry | Sequence[BaseGeometry],
) -> PanelGeometry:
    if isinstance(source, PanelGeometry):
        return source
    if isinstance(source, Mapping):
        return PanelGeometry(
            name=str(source.get("name", "panel")),
            outline=source.get("outline"),
            cutouts=list(source.get("cutouts") or []),
            holes=list(source.get("holes") or []),
            silkscreen=list(source.get("silkscreen") or []),
        )
    if isinstance(source, BaseGeometry):
        return PanelGeometry(outline=source)
    geometries = list(source)
    outline = max(geometries, key=lambda geom: geom.area) if geometries else None
    cutouts = [geom for geom in geometries if geom is not outline]
    return PanelGeometry(outline=outline, cutouts=cutouts)


# ---------------------------------------------------------------------------
# DFM
# ---------------------------------------------------------------------------


@dataclass
class DfmIssue:
    """One manufacturing-rule violation on a panel."""

    code: str
    message: str
    severity: str = "error"  # "error" | "warning"
    measured_mm: float | None = None
    required_mm: float | None = None
    location: tuple[float, float] | None = None
    polygon_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        if self.measured_mm is not None:
            payload["measured_mm"] = round(self.measured_mm, 6)
        if self.required_mm is not None:
            payload["required_mm"] = round(self.required_mm, 6)
        if self.location is not None:
            payload["location"] = [round(value, 6) for value in self.location]
        if self.polygon_index is not None:
            payload["polygon_index"] = self.polygon_index
        return payload

    def __str__(self) -> str:  # pragma: no cover - display helper
        where = f" at ({self.location[0]:.3f}, {self.location[1]:.3f})" if self.location else ""
        return f"[{self.severity}] {self.code}: {self.message}{where}"


def check_panel_dfm(
    outline_polys: BaseGeometry | Sequence[BaseGeometry],
    cutout_polys: BaseGeometry | Sequence[BaseGeometry],
    min_slot_width_mm: float = 0.8,
    min_corner_radius_mm: float = 0.4,
    min_cutout_bridge_mm: float = MIN_CUTOUT_BRIDGE_MM,
    min_edge_bridge_mm: float = MIN_EDGE_BRIDGE_MM,
    bridge_warning_mm: float = BRIDGE_WARNING_MM,
) -> list[DfmIssue]:
    """Check a panel against JLC's routing constraints.

    ``outline_polys`` is the panel's outer boundary and ``cutout_polys`` the openings to
    route.  Four rules are enforced, all measured on the real geometry a fab would route:

    * every cutout must present a passage of at least ``min_slot_width_mm`` (measured
      as the shortest wall-to-wall chord normal to the wall, i.e. what a round bit has
      to fit through);
    * every convex corner of a cutout must carry a fillet of at least
      ``min_corner_radius_mm`` — a sharp corner cannot be routed with a round bit;
    * the FR4 rib between two routed openings must be at least ``min_cutout_bridge_mm``
      (``error``, ``thin_cutout_bridge``), and is reported as a ``warning``
      (``narrow_cutout_bridge``) while it is below ``bridge_warning_mm`` — a rib that
      narrow will not survive routing or handling even when it is technically present;
    * the material between a cutout and the panel edge must be at least
      ``min_edge_bridge_mm`` (``error``, ``thin_edge_bridge``), otherwise the rim of the
      panel is cut through.

    Openings that touch or overlap leave no rib at all and are reported separately
    (``merged_cutouts``): that is a design choice — one larger opening — not a thin bridge,
    so conflating the two would send a user hunting for material that never existed.

    See :mod:`eda_core.geometry.dfm` for the geometry behind every measurement.
    """
    issues: list[DfmIssue] = []
    outlines = _as_geometry_list(outline_polys)
    cutouts = _as_geometry_list(cutout_polys)

    if not outlines:
        issues.append(
            DfmIssue(
                code="missing_outline",
                message="panel has no outer boundary polygon",
                severity="error",
            )
        )
    for index, outline in enumerate(outlines):
        if outline.is_empty or outline.area <= 0:
            issues.append(
                DfmIssue(
                    code="invalid_outline",
                    message="panel outline is empty or has zero area",
                    polygon_index=index,
                )
            )

    usable_cutouts: list[tuple[int, Polygon]] = []
    for index, cutout in enumerate(cutouts):
        usable = cutout.buffer(0)
        if usable.is_empty or usable.area <= 0:
            issues.append(
                DfmIssue(
                    code="invalid_cutout",
                    message="cutout is empty or has zero area",
                    polygon_index=index,
                )
            )
            continue
        parts = list(usable.geoms) if isinstance(usable, MultiPolygon) else [usable]
        for part in parts:
            width = minimum_slot_width(part)
            if width > 0 and width < min_slot_width_mm - MEASUREMENT_TOLERANCE_MM:
                centroid = part.centroid
                issues.append(
                    DfmIssue(
                        code="min_slot_width",
                        message=(
                            f"cutout #{index} narrowest passage is {width:.3f} mm, "
                            f"below the {min_slot_width_mm:.3f} mm routable minimum"
                        ),
                        measured_mm=width,
                        required_mm=min_slot_width_mm,
                        location=(centroid.x, centroid.y),
                        polygon_index=index,
                    )
                )
            for point, interior, radius in sharp_corners(
                part, min_corner_radius_mm=min_corner_radius_mm
            ):
                issues.append(
                    DfmIssue(
                        code="sharp_inner_corner",
                        message=(
                            f"cutout #{index} has an unfilleted {interior:.1f}deg inner corner "
                            f"(fillet {radius:.3f} mm < {min_corner_radius_mm:.3f} mm)"
                        ),
                        measured_mm=radius,
                        required_mm=min_corner_radius_mm,
                        location=(point[0], point[1]),
                        polygon_index=index,
                    )
                )
        usable_cutouts.append((index, usable))

    issues.extend(
        _bridge_issues(
            usable_cutouts,
            min_cutout_bridge_mm=min_cutout_bridge_mm,
            bridge_warning_mm=bridge_warning_mm,
        )
    )
    for outline in outlines:
        issues.extend(
            _edge_bridge_issues(outline, usable_cutouts, min_edge_bridge_mm=min_edge_bridge_mm)
        )
    return issues


def _bridge_issues(
    usable_cutouts: Sequence[tuple[int, Polygon]],
    *,
    min_cutout_bridge_mm: float,
    bridge_warning_mm: float,
) -> list[DfmIssue]:
    """Ribs between neighbouring openings: error below the minimum, warning below 1.2 mm."""
    issues: list[DfmIssue] = []
    for position, (first_index, first) in enumerate(usable_cutouts):
        for second_index, second in usable_cutouts[position + 1 :]:
            gap = bridge_gap(first, second)
            first_centroid = first.centroid
            second_centroid = second.centroid
            location = (
                (first_centroid.x + second_centroid.x) / 2.0,
                (first_centroid.y + second_centroid.y) / 2.0,
            )
            pair = f"cutouts #{first_index} and #{second_index}"
            if gap is None:
                issues.append(
                    DfmIssue(
                        code="merged_cutouts",
                        message=(
                            f"{pair} touch or overlap, so there is no FR4 rib between them; "
                            f"they route as one continuous opening"
                        ),
                        severity="warning",
                        location=location,
                        polygon_index=first_index,
                    )
                )
                continue
            if gap < min_cutout_bridge_mm - MEASUREMENT_TOLERANCE_MM:
                issues.append(
                    DfmIssue(
                        code="thin_cutout_bridge",
                        message=(
                            f"{pair} leave only {gap:.3f} mm of FR4 between them, "
                            f"below the {min_cutout_bridge_mm:.3f} mm minimum bridge"
                        ),
                        severity="error",
                        measured_mm=gap,
                        required_mm=min_cutout_bridge_mm,
                        location=location,
                        polygon_index=first_index,
                    )
                )
            elif gap < bridge_warning_mm - MEASUREMENT_TOLERANCE_MM:
                issues.append(
                    DfmIssue(
                        code="narrow_cutout_bridge",
                        message=(
                            f"{pair} leave only {gap:.3f} mm of FR4 between them; "
                            f"routable but below the recommended {bridge_warning_mm:.1f} mm"
                        ),
                        severity="warning",
                        measured_mm=gap,
                        required_mm=bridge_warning_mm,
                        location=location,
                        polygon_index=first_index,
                    )
                )
    return issues


def _edge_bridge_issues(
    outline: BaseGeometry,
    usable_cutouts: Sequence[tuple[int, Polygon]],
    *,
    min_edge_bridge_mm: float,
) -> list[DfmIssue]:
    """Material between an opening and the panel rim: too little means the edge is cut through."""
    issues: list[DfmIssue] = []
    for index, cutout in usable_cutouts:
        gap = edge_gap(outline, cutout)
        centroid = cutout.centroid
        if gap is None:
            issues.append(
                DfmIssue(
                    code="cutout_breaches_edge",
                    message=(
                        f"cutout #{index} touches or crosses the panel edge, so the rim is "
                        f"cut through"
                    ),
                    severity="error",
                    required_mm=min_edge_bridge_mm,
                    location=(centroid.x, centroid.y),
                    polygon_index=index,
                )
            )
        elif gap < min_edge_bridge_mm - MEASUREMENT_TOLERANCE_MM:
            issues.append(
                DfmIssue(
                    code="thin_edge_bridge",
                    message=(
                        f"cutout #{index} leaves only {gap:.3f} mm of FR4 to the panel edge, "
                        f"below the {min_edge_bridge_mm:.3f} mm minimum"
                    ),
                    severity="error",
                    measured_mm=gap,
                    required_mm=min_edge_bridge_mm,
                    location=(centroid.x, centroid.y),
                    polygon_index=index,
                )
            )
    return issues


def _as_geometry_list(
    source: BaseGeometry | Sequence[BaseGeometry] | None,
) -> list[BaseGeometry]:
    if source is None:
        return []
    if isinstance(source, BaseGeometry):
        return [source]
    return [geometry for geometry in source if geometry is not None]
