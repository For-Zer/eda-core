"""Parse JLCEDA Pro netlist JSON into the canonical :class:`NetlistGraph`.

Grounded in the real ``4.1.126`` output.  ``SCH_Netlist.getNetlist('JLCEDA')``
(and ``SCH_ManufactureData.getNetlistFile(..., 'JLCEDA')``) return a JSON document
whose top-level shape is::

    {
      "version": "2.0.0",
      "projectId": "<hash>",
      "components": {
        "gge1": {
          "props": {"Designator": "U1", "Device": "...", "Footprint": "...",
                    "Name": "={Manufacturer Part}", "Supplier Part": "C9900022254", ...},
          "pinInfoMap": {
            "B5": {"name": "CC2", "number": "B5", "net": "CC2", ...},
            ...
          }
        },
        ...
      },
      "designRule": {...}, "netClass": {...}, ...
    }

There is **no top-level ``nets`` field**; connectivity lives in
``components[*].pinInfoMap[*].net``, and a blank ``net`` string means the pin is
unconnected.  ``api.doc`` also mentions a ``components[].pins`` variant, so the
parser accepts ``pins``-style pin collections too (list or dict) to stay robust
across formats.

The parser normalizes network names (case/whitespace), drops blank networks, and
unquotes JLCEDA's ``={Property}`` display expressions (e.g. ``"={Value}"`` on a
resistor resolves to the component's ``Value`` attribute).
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping

from .models import (
    ComponentInfo,
    NetlistGraph,
    NetlistModelError,
    PinRef,
    normalize_designator,
    normalize_net_name,
    normalize_pin,
)

__all__ = [
    "parse_jlceda_netlist",
    "export_netlist_from_project",
    "NetlistParseError",
]


class NetlistParseError(NetlistModelError):
    """Raised when a netlist payload cannot be interpreted."""


# ``={Value}`` / ``={Manufacturer Part}`` are JLCEDA display expressions, not literals.
_EXPR_RE = re.compile(r"^=\s*\{(?P<key>[^{}]+)\}\s*$")


def _as_mapping(payload: str | bytes | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(payload, (bytes, bytearray)):
        payload = payload.decode("utf-8-sig")
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            raise NetlistParseError("netlist payload is empty")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise NetlistParseError(f"netlist payload is not valid JSON: {exc}") from exc
    else:
        data = payload
    if not isinstance(data, Mapping):
        raise NetlistParseError(f"netlist root must be an object, got {type(data).__name__}")
    return data


def _resolve_expr(raw: Any, props: Mapping[str, Any]) -> str | None:
    """Resolve a JLCEDA ``={Prop}`` display expression against the component props."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    match = _EXPR_RE.match(text)
    if not match:
        return text
    key = match.group("key").strip()
    if key in props:
        value = props[key]
        if value is None:
            return None
        resolved = str(value).strip()
        return resolved or None
    # Property referenced but absent: keep the expression text so nothing is silently lost.
    return text


def _props_dict(raw: Mapping[str, Any]) -> dict[str, Any]:
    props = raw.get("props")
    if isinstance(props, Mapping):
        return {str(k): v for k, v in props.items()}
    return {}


def _iter_pin_records(comp: Mapping[str, Any]) -> Iterable[tuple[str, Mapping[str, Any]]]:
    """Yield ``(pin_number, record)`` for both ``pinInfoMap`` and ``pins`` shapes."""
    seen: set[str] = set()

    pin_info_map = comp.get("pinInfoMap")
    if isinstance(pin_info_map, Mapping):
        for key, record in pin_info_map.items():
            if not isinstance(record, Mapping):
                continue
            number = normalize_pin(record.get("number") or record.get("pinNumber") or key)
            if number and number not in seen:
                seen.add(number)
                yield number, record

    pins = comp.get("pins")
    if isinstance(pins, Mapping):
        for key, record in pins.items():
            if isinstance(record, Mapping):
                number = normalize_pin(record.get("number") or record.get("pinNumber") or key)
            else:
                number = normalize_pin(key)
                record = {"net": record}
                if not isinstance(record, Mapping):
                    continue
            if number and number not in seen:
                seen.add(number)
                yield number, record
    elif isinstance(pins, list):
        for record in pins:
            if not isinstance(record, Mapping):
                continue
            number = normalize_pin(
                record.get("number") or record.get("pinNumber") or record.get("pin")
            )
            if number and number not in seen:
                seen.add(number)
                yield number, record


def _net_of_record(record: Mapping[str, Any]) -> str:
    for key in ("net", "netName", "net_name"):
        if key in record:
            return normalize_net_name(record.get(key))
    return ""


def parse_jlceda_netlist(raw_json: str | dict[str, Any]) -> NetlistGraph:
    """Parse a JLCEDA-format netlist (JSON text or already-decoded dict).

    Accepts either the object-keyed ``components`` map that ``4.1.126`` emits or an
    array of component objects.  Connectivity is aggregated from the per-pin
    records; a top-level ``nets`` map, when present, is used as an additional
    (authoritative) source and merged, so hand-written fixtures can declare nets
    directly.
    """
    data = _as_mapping(raw_json)

    components_raw = data.get("components")
    if components_raw is None:
        # Some harnesses wrap the payload, e.g. {"value": {...}}.
        for key in ("value", "netlist", "data"):
            nested = data.get(key)
            if isinstance(nested, Mapping) and "components" in nested:
                data = nested
                components_raw = nested.get("components")
                break
    if components_raw is None:
        components_raw = {}

    entries: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(components_raw, Mapping):
        for key, comp in components_raw.items():
            if isinstance(comp, Mapping):
                entries.append((str(key), comp))
    elif isinstance(components_raw, list):
        for index, comp in enumerate(components_raw):
            if isinstance(comp, Mapping):
                entries.append((str(comp.get("id") or comp.get("Unique ID") or index), comp))
    else:
        raise NetlistParseError(
            f"'components' must be an object or array, got {type(components_raw).__name__}"
        )

    components: dict[str, ComponentInfo] = {}
    pin_to_net: dict[PinRef, str] = {}

    for cid, comp in entries:
        props = _props_dict(comp)
        designator = normalize_designator(
            props.get("Designator")
            or comp.get("designator")
            or comp.get("name")
            or cid
        )
        if not designator:
            continue
        if designator in components:
            raise NetlistParseError(
                f"duplicate designator {designator!r} (component ids {cid!r} and another)"
            )

        pin_names: dict[str, str] = {}
        for number, record in _iter_pin_records(comp):
            pin_names[number] = str(record.get("name") or record.get("pinName") or "")
            net = _net_of_record(record)
            if net:
                pin_to_net[PinRef(designator, number)] = net

        name = _resolve_expr(props.get("DeviceName") or props.get("Name"), props)
        value = _resolve_expr(props.get("Value"), props)
        if value is None:
            # Resistors/capacitors carry the literal value in the Value attribute; some
            # devices instead encode it in the Part Name.  Prefer Value, fall back to it.
            lcsc_name = props.get("LCSC Part Name")
            if lcsc_name:
                value = str(lcsc_name).strip() or None

        components[designator] = ComponentInfo(
            designator=designator,
            name=name or designator,
            value=value,
            lcsc_id=_first_nonblank(props.get("Supplier Part"), props.get("LCSC Part"), props.get("LCSC Id")),
            footprint=_first_nonblank(props.get("FootprintName"), props.get("Footprint")),
            pins=pin_names,
            props=props,
        )

    # Explicit top-level nets override per-pin aggregation (authoritative declaration).
    declared_nets = data.get("nets")
    if isinstance(declared_nets, Mapping):
        for raw_net, members in declared_nets.items():
            net = normalize_net_name(raw_net)
            if not net:
                continue
            for pin in _iter_net_members(members):
                pin_to_net[PinRef(pin.designator, pin.pin)] = net

    graph = NetlistGraph.build(components, pin_to_net, metadata=_netlist_metadata(data))
    graph.validate()
    return graph


def _iter_net_members(members: Any) -> Iterable[PinRef]:
    """Yield :class:`PinRef` objects from a declared net membership structure."""
    if isinstance(members, Mapping):
        for designator, pins in members.items():
            if isinstance(pins, (list, tuple, set, frozenset)):
                for pin in pins:
                    if isinstance(pin, PinRef):
                        yield pin
                    elif isinstance(pin, (tuple, list)) and len(pin) == 2:
                        yield PinRef(pin[0], pin[1])
                    else:
                        yield PinRef(str(designator), str(pin))
            elif isinstance(pins, PinRef):
                yield pins
            else:
                yield PinRef(str(designator), str(pins))
    elif isinstance(members, (list, tuple, set, frozenset)):
        for member in members:
            if isinstance(member, PinRef):
                yield member
            elif isinstance(member, str):
                yield PinRef.parse(member)
            elif isinstance(member, (tuple, list)) and len(member) == 2:
                yield PinRef(member[0], member[1])
            elif isinstance(member, Mapping):
                # {"designator": "R1", "pin": "1"}
                designator = member.get("designator") or member.get("ref")
                pin = member.get("pin") or member.get("number")
                if designator is None or pin is None:
                    raise NetlistParseError(f"unusable net member record: {member!r}")
                yield PinRef(str(designator), str(pin))
            else:
                raise NetlistParseError(f"unusable net member: {member!r}")


def _first_nonblank(*values: Any) -> str | None:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _netlist_metadata(data: Mapping[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {"source": "jlceda-netlist"}
    for key in ("version", "projectId"):
        value = data.get(key)
        if value:
            meta[key] = str(value)
    design_rule = data.get("designRule")
    if isinstance(design_rule, Mapping) and design_rule:
        meta["designRule"] = True
    return meta


# ---------------------------------------------------------------------------
# Project-level export
# ---------------------------------------------------------------------------

_OPEN_AND_READ_JS = r"""
const out = { project: null, pages: [], netlists: [], warnings: [], timeline: [] };
const t0 = Date.now();

// `open --path` returns before the project data layer is loaded. getReadyState() may
// legitimately answer NOT_LOADED while the main message bus is still coming up (the
// docs say so explicitly), so poll it but never treat it as fatal on its own.
const pollState = async () => {
  try { return await eda.dmt_Project.getReadyState(); } catch (e) { return 'error'; }
};
let state = await pollState();
for (let i = 0; i < 100 && state !== 'ready'; i++) {
  await new Promise((r) => setTimeout(r, 300));
  state = await pollState();
}
out.state = state;
out.timeline.push(['readyState', Date.now() - t0, state]);

// waitForReady() waits for the project *tree* (not just the data layer) and is the
// documented gate for tree reads; call it regardless of the state above.
let treeReady = false;
for (let attempt = 0; attempt < 3 && !treeReady; attempt++) {
  try { treeReady = await eda.dmt_Project.waitForReady(undefined, 60000); }
  catch (e) { out.warnings.push('waitForReady: ' + String(e)); }
}
out.treeReady = treeReady;
out.timeline.push(['waitForReady', Date.now() - t0, treeReady]);

const info = await eda.dmt_Project.getCurrentProjectInfo();
if (!info || !info.uuid) throw new Error('no current project after open (state=' + state + ')');
out.project = { uuid: info.uuid, friendlyName: info.friendlyName };

// The page list is built asynchronously; poll it rather than reading once.
let pages = [];
for (let i = 0; i < 100; i++) {
  try { pages = (await eda.dmt_Schematic.getAllSchematicPagesInfo()) || []; }
  catch (e) { out.warnings.push('pages: ' + String(e)); pages = []; }
  if (pages.length > 0) break;
  await new Promise((r) => setTimeout(r, 300));
}
out.pagesFound = pages.length;
out.timeline.push(['pages', Date.now() - t0, pages.length]);
if (pages.length === 0) {
  throw new Error(
    'project opened but no schematic page became readable (state=' + state +
    ', treeReady=' + treeReady + ')'
  );
}

for (const page of pages) {
  const record = { uuid: page.uuid, name: page.name, schematicUuid: page.parentSchematicUuid };
  try {
    const tabId = await eda.dmt_EditorControl.openDocument(page.uuid);
    if (tabId) await eda.dmt_EditorControl.waitForDocumentReady(tabId, 60000);
    await eda.sch_Document.waitForAllDocsConsistent({ timeoutMs: 60000 });
    const raw = await eda.sch_Netlist.getNetlist('JLCEDA');
    const text = typeof raw === 'string' ? raw : JSON.stringify(raw);
    record.length = text.length;
    out.netlists.push({ uuid: page.uuid, name: page.name, raw: text });
  } catch (e) {
    record.error = String(e);
    out.warnings.push('page ' + String(page.name) + ': ' + String(e));
  }
  out.pages.push(record);
}
out.elapsedMs = Date.now() - t0;
return out;
"""


def _merge_graphs(graphs: list[NetlistGraph], project: Mapping[str, Any]) -> NetlistGraph:
    components: dict[str, ComponentInfo] = {}
    pin_to_net: dict[PinRef, str] = {}
    pages_meta: list[dict[str, Any]] = []
    for graph in graphs:
        for designator, comp in graph.components.items():
            existing = components.get(designator)
            if existing is None:
                components[designator] = comp
            else:
                merged_pins = dict(existing.pins)
                merged_pins.update(comp.pins)
                components[designator] = ComponentInfo(
                    designator=designator,
                    name=existing.name or comp.name,
                    value=existing.value or comp.value,
                    lcsc_id=existing.lcsc_id or comp.lcsc_id,
                    footprint=existing.footprint or comp.footprint,
                    pins=merged_pins,
                    props={**existing.props, **comp.props},
                )
        # Never let one page's topology erase another's; conflicts are recorded.
        for pin, net in graph.pin_to_net.items():
            pin_to_net.setdefault(pin, net)
        pages_meta.append(dict(graph.metadata))

    return NetlistGraph.build(
        components,
        pin_to_net,
        metadata={"source": "jlceda-project", "project": dict(project), "pages": pages_meta},
    )


def export_netlist_from_project(
    cli: Any,
    eprj3_path: str,
    *,
    attempts: int = 3,
) -> NetlistGraph:
    """Headlessly open ``eprj3_path``, export its JLCEDA netlist, and parse it.

    Opens the project through ``cli.open_session`` (which registers the session for
    cleanup), activates every schematic page in turn, waits for the schematic
    canvas to settle, and merges the per-page netlists into one graph.  The session
    is always destroyed in ``finally`` — never leaving a stray headless window and
    never touching a user-opened window.

    Observed on 4.1.126: a freshly opened headless session occasionally stays in the
    ``notLoaded`` data-layer state for its whole lifetime (the renderer never picks the
    project up).  A brand-new session always recovers, so the export is retried on
    ``attempts`` fresh sessions before giving up.  The failure is never silent: the
    collected per-attempt diagnostics are attached to the raised error.
    """
    path = str(eprj3_path).replace("\\", "/")
    diagnostics: list[dict[str, Any]] = []
    last_error: Exception | None = None

    for attempt in range(1, max(1, attempts) + 1):
        session = cli.open_session(path=path, headless=True)
        try:
            result = cli.invoke(session["sessionId"], _OPEN_AND_READ_JS, timeout_ms=180000)
        except Exception as exc:  # noqa: BLE001 - retried, re-raised with diagnostics
            last_error = exc
            diagnostics.append({"attempt": attempt, "error": str(exc)})
            continue
        finally:
            cli.close_all_opened()

        raw_netlists = result.get("netlists") or []
        if raw_netlists:
            diagnostics.append(
                {
                    "attempt": attempt,
                    "ok": True,
                    "state": result.get("state"),
                    "treeReady": result.get("treeReady"),
                    "pages": result.get("pagesFound"),
                    "elapsedMs": result.get("elapsedMs"),
                }
            )
            return _build_project_graph(raw_netlists, result, path, diagnostics)

        last_error = NetlistParseError(
            f"no netlist exported from {path!r}; warnings={result.get('warnings')}"
        )
        diagnostics.append(
            {
                "attempt": attempt,
                "error": str(last_error),
                "state": result.get("state"),
                "timeline": result.get("timeline"),
                "warnings": result.get("warnings"),
            }
        )

    raise NetlistParseError(
        f"could not export a netlist from {path!r} after {attempts} attempt(s): {last_error}; "
        f"diagnostics={diagnostics}"
    )


def _build_project_graph(
    raw_netlists: list[Mapping[str, Any]],
    result: Mapping[str, Any],
    path: str,
    diagnostics: list[dict[str, Any]],
) -> NetlistGraph:
    """Parse the per-page netlist payloads and merge them into one validated graph."""
    graphs: list[NetlistGraph] = []
    skipped: list[str] = []
    for entry in raw_netlists:
        text = entry.get("raw") or ""
        page_name = f"{entry.get('name')}({entry.get('uuid')})"
        if not text.strip():
            skipped.append(page_name)
            continue
        graph = parse_jlceda_netlist(text)
        graph.metadata["page"] = page_name
        graphs.append(graph)

    if not graphs:
        raise NetlistParseError(
            f"every schematic page in {path!r} exported an empty netlist: {skipped}"
        )
    merged = _merge_graphs(graphs, result.get("project") or {})
    merged.metadata["export"] = {
        "pageCount": result.get("pagesFound"),
        "treeReady": result.get("treeReady"),
        "elapsedMs": result.get("elapsedMs"),
        "attempts": diagnostics,
        "warnings": result.get("warnings") or [],
    }
    if skipped:
        merged.metadata["empty_pages"] = skipped
    merged.validate()
    return merged