"""Reads the open board from KiCad over IPC and writes the texts back."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from kipy import KiCad
from kipy.board_types import (
    BoardArc, BoardBezier, BoardCircle, BoardPolygon, BoardRectangle, BoardSegment, BoardShape, BoardText, BoardTextBox, Field,
    FootprintInstance, Pad, Zone, to_concrete_board_shape,
)
from kipy.common_types import Arc, Bezier, Circle, Polygon, Rectangle, Segment, Text
from kipy.geometry import Vector2
from kipy.proto.board import board_types_pb2
from kipy.proto.board.board_pb2 import BoardLayerClass
from kipy.proto.board.board_types_pb2 import BoardLayer
from kipy.proto.common.commands import editor_commands_pb2

from .geometry import Rect, Shape, arc_points, circle_points, frame_of, hull, rotate, to_frame
from .kicad_call import REQUEST_TIMEOUT_MS, ask, committed
from .model import Board, Component, Options, Result, Surface, TextItem
from .placer import box_shape, upright

MM = 1e6
SURFACES = {
    BoardLayer.BL_F_SilkS: Surface("F", "silk"),
    BoardLayer.BL_B_SilkS: Surface("B", "silk"),
    BoardLayer.BL_F_Fab: Surface("F", "fab"),
    BoardLayer.BL_B_Fab: Surface("B", "fab"),
}
LAYER_OF = {s: layer for layer, s in SURFACES.items()}
MASKS = {BoardLayer.BL_F_Mask: "F", BoardLayer.BL_B_Mask: "B"}
COPPER = {BoardLayer.BL_F_Cu: "F", BoardLayer.BL_B_Cu: "B"}
COURTYARDS = {BoardLayer.BL_F_CrtYd: "F", BoardLayer.BL_B_CrtYd: "B"}
CHUNK = 200  # items per request


class BoardChanged(RuntimeError):
    pass


@dataclass
class Rules:
    """From the project's board setup; None where it cannot be read."""

    silk_clearance: Optional[float] = None
    min_text_height: Optional[float] = None
    min_text_stroke: Optional[float] = None
    mask_expansion: float = 0.0
    text_size: Optional[Tuple[float, float, float]] = None  # default silkscreen text: width, height, stroke


@dataclass
class Session:
    """An open board: what was read, and what is needed to write it back."""

    kicad: KiCad
    ipc: object
    name: str
    project_dir: str
    board: Board = field(default_factory=Board)
    rules: Rules = field(default_factory=Rules)
    footprints: List[FootprintInstance] = field(default_factory=list)
    # per text in board.texts: footprint index (or None) and the text's id
    owners: List[Tuple[Optional[int], str]] = field(default_factory=list)
    free_texts: Dict[str, BoardText] = field(default_factory=dict)
    fingerprint: str = ""


def connect() -> Session:
    kicad = KiCad(timeout_ms=REQUEST_TIMEOUT_MS)
    ipc = ask(kicad.get_board)
    return Session(kicad, ipc, ipc.name, ipc.document.project.path)


# ---- shapes ------------------------------------------------------------


def xy(v: Vector2) -> Tuple[float, float]:
    return v.x / MM, v.y / MM


def outline_points(line) -> np.ndarray:
    pts: List = []
    for node in line.nodes:
        if node.has_arc:
            pts += list(arc_points(xy(node.arc.start), xy(node.arc.mid), xy(node.arc.end)))
        elif node.has_point:
            pts.append(xy(node.point))
    return np.array(pts, dtype=float).reshape(-1, 2)


def polygon_shapes(polygons: Iterable, radius: float = 0.0, filled: bool = True) -> List[Shape]:
    out = []
    for p in polygons:
        ring = outline_points(p.outline)
        if len(ring) < 2:
            continue
        if filled:
            out.append(Shape(ring, radius, True, [h for h in map(outline_points, p.holes) if len(h) > 2]))
        else:
            out.append(Shape(np.vstack((ring, ring[:1])), radius))
    return out


def shapes_of(s) -> List[Shape]:
    """A graphic shape, of the board or of a drawn text."""
    r = s.attributes.stroke.width / MM / 2
    filled = s.attributes.fill.filled
    if isinstance(s, (BoardSegment, Segment)):
        return [Shape([xy(s.start), xy(s.end)], r)]
    if isinstance(s, (BoardArc, Arc)):
        return [Shape(arc_points(xy(s.start), xy(s.mid), xy(s.end)), r)]
    if isinstance(s, (BoardBezier, Bezier)):
        t = np.linspace(0, 1, 25)[:, None]
        a, b, c, d = (np.array(xy(p)) for p in (s.start, s.control1, s.control2, s.end))
        return [Shape((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t**2 * c + t**3 * d, r)]
    if isinstance(s, (BoardCircle, Circle)):
        ring = circle_points(*xy(s.center), s.radius() / MM)
    elif isinstance(s, (BoardRectangle, Rectangle)):
        (x0, y0), (x1, y1) = xy(s.top_left), xy(s.bottom_right)
        ring = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    elif isinstance(s, (BoardPolygon, Polygon)):
        return polygon_shapes(s.polygons, r, filled)
    else:
        return []
    return [Shape(ring, r, True) if filled else Shape(np.vstack((ring, ring[:1])), r)]


def hole_shape(pad: Pad) -> Optional[Shape]:
    size = pad.padstack.drill.diameter
    w, h = size.x / MM, size.y / MM
    if w <= 0 or h <= 0:
        return None
    long = max(w, h) - min(w, h)
    ends = [(-long / 2, 0), (long / 2, 0)] if w >= h else [(0, -long / 2), (0, long / 2)]
    return Shape(ends, min(w, h) / 2).placed(pad.padstack.angle.degrees, *xy(pad.position))


# ---- reading -----------------------------------------------------------


def read(session: Session, progress: Callable[[str, float], None] = lambda text, part: None) -> Session:
    """Reads the whole board into ``session``."""
    ipc = session.ipc
    s = Session(session.kicad, ipc, session.name, session.project_dir)
    progress("Reading the board...", 0.0)
    s.rules = read_rules(s)
    s.footprints = list(ask(ipc.get_footprints))
    texts = ask(ipc.get_text)
    vias = ask(ipc.get_vias)
    shapes = [to_concrete_board_shape(x) for x in ask(ipc.get_shapes)]
    zones = ask(ipc.get_zones)
    s.fingerprint = fingerprint(s.footprints, texts, vias, shapes)
    chosen = selected_ids(ipc)
    in_locked_group = locked_group_items(ipc)
    b = s.board
    if chosen is None:
        b.warnings.append("KiCad did not tell what is selected.")
        chosen = set()

    progress("Reading pads...", 0.2)
    _read_shapes(b, shapes)
    pads = [p for fp in s.footprints for p in fp.definition.pads]
    margins = {}
    for fp in s.footprints:
        o = fp.overrides.solder_mask
        for p in fp.definition.pads:
            margins[p.id.value] = _first(_pad_margin(p), o.solder_mask_margin if o else None)
    openings = _pad_openings(ipc, pads)
    for (pad, side), polygon in openings.items():
        extra = margins[pad]
        b.openings[side] += [(shape, s.rules.mask_expansion if extra is None else extra / MM) for shape in polygon_shapes([polygon])]
    for p in pads:
        hole = hole_shape(p)
        if hole is not None:
            for side in "FB":
                b.openings[side].append((hole, 0.0))
    _read_vias(b, ipc, vias, s.rules.mask_expansion)
    _read_zones(b, zones)

    progress("Reading texts...", 0.5)
    pad_shapes = defaultdict(list)
    for (pad, _), polygon in openings.items():
        pad_shapes[pad] += polygon_shapes([polygon])
    drawn: List[Tuple[TextItem, Text]] = []
    for n, fp in enumerate(s.footprints):
        b.components.append(_component(b, fp, pad_shapes, fp.id.value in in_locked_group))
        drawn += _footprint_texts(s, n, fp, chosen)
    for t in texts:
        if t.layer not in SURFACES:
            continue
        if isinstance(t, BoardTextBox):
            (x0, y0), (x1, y1) = xy(t.top_left), xy(t.bottom_right)
            b.graphics.setdefault(SURFACES[t.layer], []).append(box_shape(Rect(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))))
            continue
        item = _text_item(t, "board text", None, t.locked or t.id.value in in_locked_group, t.id.value in chosen, upright_only=False)
        s.free_texts[t.id.value] = t
        s.owners.append((None, t.id.value))
        drawn.append((item, t.as_text()))
    _read_other_items(b, ipc)
    _draw_texts(s, drawn)
    b.texts = [item for item, _ in drawn]
    progress("Read", 1.0)
    return s


def _first(*values):
    return next((v for v in values if v is not None), None)


def _pad_margin(pad: Pad) -> Optional[int]:
    return pad.padstack.front_outer_layers.solder_mask_settings.solder_mask_margin


def _pad_openings(ipc, pads: List[Pad]) -> Dict[Tuple[str, str], object]:
    """Mask polygon per pad and side."""
    out = {}
    for start in range(0, len(pads), 2000):
        part = pads[start : start + 2000]
        there = ask(lambda: ipc.check_padstack_presence_on_layers(part, list(MASKS)))
        for layer, side in MASKS.items():
            on = [p for p, layers in there.items() if layers.get(layer)]
            if not on:
                continue
            polygons = ask(lambda: ipc.get_pad_shapes_as_polygons(on, layer))
            if len(polygons) != len(on):  # kipy drops pads without a polygon, so the lists do not match
                polygons = [ask(lambda: ipc.get_pad_shapes_as_polygons(p, layer)) for p in on]
            out.update({(p.id.value, side): polygon for p, polygon in zip(on, polygons) if polygon is not None})
    return out


def _read_vias(b: Board, ipc, vias, expansion: float) -> None:
    for start in range(0, len(vias), 5000):
        for via, layers in ask(lambda: ipc.check_padstack_presence_on_layers(vias[start : start + 5000], list(MASKS))).items():
            sizes = [max(c.size.x, c.size.y) for c in via.padstack.copper_layers]
            shape = Shape([xy(via.position)], max(sizes, default=0) / MM / 2)
            for layer, side in MASKS.items():
                if layers.get(layer):
                    b.openings[side].append((shape, expansion))
                else:
                    b.tented_vias[side].append(shape)


def _read_shapes(b: Board, shapes: Iterable) -> None:
    for x in shapes:
        layer = x.layer
        if layer in SURFACES:
            b.graphics.setdefault(SURFACES[layer], []).extend(shapes_of(x))
        elif layer in MASKS:
            b.openings[MASKS[layer]] += [(shape, 0.0) for shape in shapes_of(x)]
        elif layer == BoardLayer.BL_Edge_Cuts:
            b.edges += shapes_of(x)
        elif layer in COPPER and x.solder_mask is not None and x.solder_mask.expose_copper:
            b.openings[COPPER[layer]] += [(shape, (x.solder_mask.solder_mask_margin or 0) / MM) for shape in shapes_of(x)]


def _read_zones(b: Board, zones: Iterable[Zone]) -> None:
    for z in zones:
        layers = [layer for layer in z.layers if layer in SURFACES or layer in MASKS]
        if not layers or z.type == board_types_pb2.ZoneType.ZT_RULE_AREA:
            continue
        filled = z.filled_polygons
        for layer in layers:
            shapes = polygon_shapes(filled.get(layer) or [z.outline])
            if layer in MASKS:
                b.openings[MASKS[layer]] += [(shape, 0.0) for shape in shapes]
            else:
                b.graphics.setdefault(SURFACES[layer], []).extend(shapes)


def _read_other_items(b: Board, ipc) -> None:
    """Dimensions, tables, barcodes and pictures: their boxes are kept free."""
    for getter in ("get_dimensions", "get_tables", "get_barcodes", "get_reference_images"):
        try:
            items = [x for x in ask(getattr(ipc, getter)) if getattr(x, "layer", None) in SURFACES]
            for x in items:
                box = ask(lambda: ipc.get_item_bounding_box(x, include_text=True))
                if box is not None:
                    (px, py), (w, h) = xy(box.pos), xy(box.size)
                    b.graphics.setdefault(SURFACES[x.layer], []).append(box_shape(Rect(px, py, px + w, py + h)))
        except Exception as e:  # noqa: BLE001 - an older KiCad or kipy without them
            b.warnings.append(f"{getter[4:].replace('_', ' ').capitalize()} could not be read and are not avoided ({e}).")


def _component(b: Board, fp: FootprintInstance, pad_shapes, group_locked: bool) -> Component:
    side = "B" if fp.layer == BoardLayer.BL_B_Cu else "F"
    pos, frame = xy(fp.position), frame_of(fp.orientation.degrees)

    def box(shape: Shape) -> Rect:
        return Shape(to_frame(shape.pts, frame, pos), shape.radius).bbox()

    boxes = [box(shape) for p in fp.definition.pads for shape in pad_shapes.get(p.id.value, ())]
    boxes += [box(hole) for hole in map(hole_shape, fp.definition.pads) if hole is not None]
    fab, courtyard = [], []
    shapes = [to_concrete_board_shape(x) for x in fp.definition.items if isinstance(x, BoardShape)]
    _read_shapes(b, shapes)
    for x in shapes:
        surface = SURFACES.get(x.layer)
        if surface == Surface(side, "silk"):
            boxes += [box(p) for p in shapes_of(x)]
        elif surface == Surface(side, "fab"):
            fab += [p.pts for p in shapes_of(x)]
        elif COURTYARDS.get(x.layer) == side:
            courtyard += [p.pts for p in shapes_of(x)]
    for item in fp.definition.items:
        if isinstance(item, Zone):
            _read_zones(b, [item])
        elif isinstance(item, BoardTextBox) and item.layer in SURFACES:
            (x0, y0), (x1, y1) = xy(item.top_left), xy(item.bottom_right)
            b.graphics.setdefault(SURFACES[item.layer], []).append(box_shape(Rect(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))))
    body = None
    for pts in (fab, courtyard):
        if pts:
            ring = hull(np.vstack(pts))
            if len(ring) > 2:
                body = ring
                boxes.append(box(Shape(ring)))
                break
    lib = fp.definition.id
    return Component(fp.reference_field.text.value, f"{lib.library}:{lib.name}", side, fp.orientation.degrees, pos,
                     Rect.around(boxes) or Rect(*pos, *pos), body, fp.locked or group_locked)


def _text_item(t: BoardText, kind: str, comp: Optional[int], locked: bool, selected: bool, upright_only: bool) -> TextItem:
    a = t.attributes
    w, h, stroke = a.size.x / MM, a.size.y / MM, a.stroke_width / MM
    angle = upright(a.angle) if upright_only and a.keep_upright else a.angle
    return TextItem(t.id.value, kind, t.value, SURFACES[t.layer], xy(t.position), angle, (w, h), stroke, comp=comp, locked=locked,
                    selected=selected, margin=max(stroke / 2, h / 9) if t.knockout else 0.0)


def _footprint_texts(s: Session, n: int, fp: FootprintInstance, chosen: Set[str]) -> List[Tuple[TextItem, Text]]:
    out = []
    whole = fp.id.value in chosen
    fields = [("reference", fp.reference_field), ("value", fp.value_field), ("field", fp.datasheet_field), ("field", fp.description_field)]
    fields += [("field", x) for x in fp.definition.items if isinstance(x, Field)]
    texts = [(kind, f.text) for kind, f in fields if f.visible]
    texts += [("footprint text", x) for x in fp.definition.items if isinstance(x, BoardText)]
    names = {"${REFERENCE}": fp.reference_field.text.value, "${VALUE}": fp.value_field.text.value}
    for kind, t in texts:
        if t.layer not in SURFACES:
            continue
        item = _text_item(t, kind, n, t.locked, whole or t.id.value in chosen, upright_only=True)
        for variable, value in names.items():
            item.label = item.label.replace(variable, value)
        if not item.label.strip():
            continue
        s.owners.append((n, item.key))
        out.append((item, t.as_text()))
    return out


def _draw_texts(s: Session, drawn: List[Tuple[TextItem, Text]]) -> None:
    """KiCad's own letters for every text, at the origin and not turned."""
    variables = [item for item, _ in drawn if "${" in item.label]
    if variables:
        for item, label in zip(variables, ask(lambda: s.ipc.expand_text_variables([v.label for v in variables]))):
            item.label = label
    plain = []
    for item, text in drawn:
        t = Text(text.proto)
        t.value = item.label
        t.position = Vector2.from_xy(0, 0)
        t.attributes.angle = 0
        plain.append(t)
    for (item, _), shapes in zip(drawn, text_shapes(s.kicad, plain)):
        item.glyphs = shapes


def text_shapes(kicad: KiCad, texts: List[Text]) -> List[List[Shape]]:
    out = []
    for start in range(0, len(texts), CHUNK):
        for compound in ask(lambda: kicad.get_text_as_shapes(texts[start : start + CHUNK])):
            out.append([p for x in compound.shapes for p in shapes_of(x)])
    return out


def selected_ids(ipc) -> Optional[Set[str]]:
    """Ids of the selected footprints and texts. Read without kipy's
    ``get_selection``, which fails when a single field is selected."""
    try:
        cmd = editor_commands_pb2.GetSelection()
        cmd.header.document.CopyFrom(ipc.document)
        items = ask(lambda: ipc.client.send(cmd, editor_commands_pb2.SelectionResponse)).items
    except Exception:  # noqa: BLE001
        return None
    out = set()
    for item in items:
        kind = item.type_url.rsplit(".", 1)[-1]
        message = getattr(board_types_pb2, kind, None)
        if message is None:
            continue
        m = message()
        item.Unpack(m)
        if kind == "Field":
            out.add(m.text.id.value)
        elif kind == "Group":
            out |= {i.value for i in m.items}
        elif hasattr(m, "id"):
            out.add(m.id.value)
    return out


def locked_group_items(ipc) -> Set[str]:
    try:
        return {i.value for g in ask(ipc.get_groups) if g.locked for i in g.proto.items}
    except Exception:  # noqa: BLE001 - a KiCad that does not report group locks
        return set()


def read_rules(s: Session) -> Rules:
    rules = Rules()
    try:
        with open(os.path.join(s.project_dir, os.path.splitext(s.name)[0] + ".kicad_pro"), encoding="utf-8") as f:
            r = json.load(f)["board"]["design_settings"]["rules"]
        rules.silk_clearance = r.get("min_silk_clearance")
        rules.min_text_height = r.get("min_text_height")
        rules.min_text_stroke = r.get("min_text_thickness")
    except (OSError, KeyError, TypeError, ValueError):
        pass  # not saved yet, or a project without rules
    m = re.search(r"\(pad_to_mask_clearance\s+(-?[\d.]+)\)", ask(s.ipc.get_as_string))
    if m:
        rules.mask_expansion = float(m.group(1))
    try:
        d = ask(s.ipc.get_graphics_defaults)[BoardLayerClass.BLC_SILKSCREEN].text
        rules.text_size = (d.size.x / MM, d.size.y / MM, d.stroke_width / MM)
    except Exception:  # noqa: BLE001 - only a default for the dialog
        pass
    return rules


def fingerprint(footprints, texts, vias, shapes) -> str:
    """Of all that the places depend on, whatever the order KiCad lists it in."""
    parts = sorted(hashlib.sha256(x.proto.SerializeToString(deterministic=True)).digest() for x in (*footprints, *texts, *vias, *shapes))
    return hashlib.sha256(b"".join(parts)).hexdigest()


def default_options(rules: Rules) -> Options:
    """The user's starting point: the board's own rules where they are stricter."""
    o = Options()
    if rules.silk_clearance:
        o.clearance = max(o.clearance, rules.silk_clearance)
        o.text_gap = max(o.text_gap, rules.silk_clearance)
    if rules.min_text_height:
        o.min_height = rules.min_text_height
    if rules.min_text_stroke:
        o.min_stroke = rules.min_text_stroke
    if rules.text_size:
        o.text_width, o.text_height, o.text_stroke = rules.text_size
    return o


# ---- writing -----------------------------------------------------------


def apply(s: Session, result: Result, progress: Callable[[str, float], None] = lambda text, part: None) -> int:
    """Writes the new places as one undo step. Returns the number of texts changed."""
    ipc = s.ipc
    progress("Checking the board...", 0.0)
    footprints = {fp.id.value: fp for fp in ask(ipc.get_footprints)}
    texts = ask(ipc.get_text)
    shapes = [to_concrete_board_shape(x) for x in ask(ipc.get_shapes)]
    if fingerprint(footprints.values(), texts, ask(ipc.get_vias), shapes) != s.fingerprint:
        raise BoardChanged("The board has changed since the places were calculated. Calculate again.")
    free = {t.id.value: t for t in texts if isinstance(t, BoardText)}

    changes = []
    for i, p in result.placements.items():
        if p.status not in ("placed", "hidden"):
            continue
        owner, key = s.owners[i]
        if owner is None:
            changes.append((p, None, None, free[key]))
        else:
            fp = footprints[s.footprints[owner].id.value]
            field_, text = _find_text(fp, key)
            changes.append((p, fp, field_, text))

    placed = [(p, t) for p, _, _, t in changes if p.status == "placed"]
    plain = []
    for (p, t), i in zip(placed, [i for i, p in result.placements.items() if p.status == "placed"]):
        a = t.attributes
        a.size = Vector2.from_xy(round(p.size[0] * MM), round(p.size[1] * MM))
        a.stroke_width = round(p.stroke * MM)
        a.angle = p.angle
        t.layer = LAYER_OF[p.surface]
        x = Text(t.as_text().proto)
        x.value = s.board.texts[i].label
        x.position = Vector2.from_xy(0, 0)
        x.attributes.angle = 0
        plain.append(x)
    # KiCad draws each text at the origin, level; its middle there says where to put it
    for (p, t), glyphs in zip(placed, text_shapes(s.kicad, plain)):
        box = Rect.around([g.bbox() for g in glyphs])
        (dx, dy), = rotate(np.array([(box.cx, box.cy)]), p.angle)
        cx, cy = p.center
        t.position = Vector2.from_xy(round((cx - dx) * 1000) * 1000, round((cy - dy) * 1000) * 1000)
    changed = {}
    for p, fp, field_, t in changes:
        if p.status == "hidden":
            if field_ is None:
                continue
            field_.visible = False
        item = t if fp is None else fp
        changed[item.id.value] = item
    items = list(changed.values())
    if not items:
        return 0

    def write():
        for start in range(0, len(items), CHUNK):
            progress("Writing the texts...", start / len(items))
            ask(lambda: ipc.update_items(items[start : start + CHUNK]))

    committed(ipc, "Place silkscreen texts", write)
    progress("Done", 1.0)
    return len(changes)


def _find_text(fp: FootprintInstance, key: str) -> Tuple[Optional[Field], BoardText]:
    fields = [fp.reference_field, fp.value_field, fp.datasheet_field, fp.description_field]
    for f in fields + [x for x in fp.definition.items if isinstance(x, Field)]:
        if f.text.id.value == key:
            return f, f.text
    for t in fp.definition.items:
        if isinstance(t, BoardText) and t.id.value == key:
            return None, t
    raise BoardChanged("A text is no longer on the board. Calculate again.")


def select(s: Session, indexes: Iterable[int]) -> None:
    """Selects the footprints (or board texts) of the given texts in KiCad."""
    ipc = s.ipc
    items = {}
    for i in indexes:
        owner, key = s.owners[i]
        item = s.free_texts[key] if owner is None else s.footprints[owner]
        items[item.id.value] = item
    ask(ipc.clear_selection)
    if items:
        ask(lambda: ipc.add_to_selection(list(items.values())))
