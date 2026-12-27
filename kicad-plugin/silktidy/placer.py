"""Finds a place for every text.

1. Everything that cannot move is drawn on a grid per printed layer: solder mask
   openings, holes, the board edge, graphics, fixed texts and component bodies.
2. Every text gets a list of places that are free on that grid, with a cost: far
   from its component, off centre, turned, nearer to another component.
3. Texts are given places in sweeps. Two texts may share a place at first, at a
   price that rises until one of them moves away. What is left is untangled by
   moving a neighbour out of the way.
4. Only a text that still has no place gets a smaller size, one step at a time;
   when it is at its smallest, the neighbours in its way do too.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from .geometry import Grid, Rect, Shape, Window, CORNERS, bounds, box_points, distances, frame_of, from_frame, overlaps, point_in
from .model import SIDES, Board, Options, Placement, Result, Surface, TextItem

# costs, in millimetres of distance from the component
ALIGN = 0.9  # at the end of a side instead of its middle
DIAGONAL = 1.0  # off a corner
TURNED = 0.9  # not in the wanted direction
LEVEL = 2.5  # level beside a component that is not, when the text should follow it
AMBIGUOUS = 4.0  # another component is nearer
OVER_VIA = 1.5  # silk: all of the text on tented vias
ON_LINE = 1.5  # fab: a drawn line runs through the text
OVER_BODY = 3.0  # fab: all of the text on another component
SHRINK = 6.0  # per 100 %
UNDER_OWN_BODY = 20.0
UNLIKE_NEIGHBOURS = 0.7  # like components beside it have theirs on another side
MOVED = 0.05  # per mm, so that nothing moves without a reason
SIDE_COST = {
    "above": (0.0, 0.3, 0.5, 0.5),
    "below": (0.3, 0.0, 0.5, 0.5),
    "left": (0.5, 0.5, 0.0, 0.3),
    "right": (0.5, 0.5, 0.3, 0.0),
    "any": (0.0, 0.0, 0.0, 0.0),
}  # for above, below, left, right

SWEEPS = 14
SHRINK_STEP = 0.1
MAX_PLACES = 260  # kept per text and size
MAX_TRIES = 12000  # places looked at per angle
FIRST_LOOK = 900  # of these the distance to other components is measured
MAX_CELLS = 24e6
NEIGHBOUR_REACH = 8.0  # mm between components that should look alike
UNREADABLE = 0.2  # mm; a text this low was made small to hide it
INSIDE = 4  # slot of a text inside its component's outline


@dataclass
class Places:
    """Free places of one text: parallel arrays."""

    box: np.ndarray  # n x 5: cx, cy, width, height, frame
    cost: np.ndarray
    angle: np.ndarray
    scale: np.ndarray
    slot: np.ndarray  # side of the component, + 5 when standing, + 10 when level beside a turned component
    under: np.ndarray  # under its own component
    doubt: np.ndarray  # another component is nearer

    def __len__(self):
        return len(self.cost)

    @staticmethod
    def join(parts: List["Places"]) -> "Places":
        return Places(*(np.concatenate([getattr(p, n) for p in parts]) for n in Places.__dataclass_fields__))


class Layers:
    """The grid layers of one printed surface."""

    def __init__(self, grid: Grid):
        self.hard = grid.empty()
        self.soft = grid.empty()
        self.bodies = grid.empty(np.int16)  # number of components on a cell


def upright(angle: float) -> float:
    """KiCad keeps footprint texts readable: the angle in (-90, 90]."""
    a = angle % 180
    return a - 180 if a > 90 else a


class Placer:
    def __init__(self, board: Board, options: Options, progress: Callable[[str, float], None] = lambda text, part: None,
                 cancelled: Callable[[], bool] = lambda: False):
        self.board, self.o = board, options
        self.progress, self.cancelled = progress, cancelled
        self.warnings: List[str] = []
        self.skipped: Dict[int, str] = {}
        self.movable: List[int] = []
        for i, t in enumerate(board.texts):
            why = self._why_not(t)
            if why is None:
                self.movable.append(i)
            elif why:
                self.skipped[i] = why
        self.target = {i: self._target(board.texts[i]) for i in self.movable}
        self.wanted = {i: self._wanted_size(board.texts[i]) for i in self.movable}
        self.box = {i: board.texts[i].local_box() for i in self.movable}
        self.cores = np.array([c.core_box for c in board.components], dtype=float).reshape(-1, 5)
        self.core_bounds = bounds(self.cores)
        self.sides = np.array([c.side for c in board.components])
        self.is_container = self._containers()
        self._draw()

    # ---- what to place -------------------------------------------------

    def _why_not(self, t: TextItem) -> Optional[str]:
        """None: place it. Empty: not asked for. Otherwise what to report."""
        o = self.o
        wanted = {"reference": o.references, "value": o.values, "field": o.other_fields,
                  "footprint text": o.footprint_texts, "board text": o.board_texts}[t.kind]
        if not wanted or t.surface.side not in SIDES[o.side] or (o.selected_only and not t.selected):
            return ""
        if t.surface.kind != "silk" and t.kind != "value":
            return ""
        if t.size[1] < UNREADABLE:
            return "too small to be meant for reading"
        if t.locked:
            return "locked"
        if t.comp is not None and self.board.components[t.comp].locked and not o.locked_footprints:
            return "its footprint is locked"
        if not t.glyphs:
            return ""
        return None

    def _target(self, t: TextItem) -> Surface:
        if t.kind == "value" and self.o.value_layer != "keep":
            return Surface(t.surface.side, self.o.value_layer)
        return t.surface

    def _wanted_size(self, t: TextItem) -> Tuple[float, float, float]:
        o = self.o
        return (o.text_width, o.text_height, o.text_stroke) if o.set_size else (*t.size, t.stroke)

    def _containers(self) -> np.ndarray:
        """Components with others inside their outline (shields, modules, card
        outlines): they do not hide what is printed there. Logos and the like,
        which have no body, do not count."""
        comps = self.board.components
        out = np.zeros(len(comps), bool)
        if not comps:
            return out
        x, y = self.cores[:, 0], self.cores[:, 1]
        for i, c in enumerate(comps):
            if c.body is None or len(c.body) < 3:
                continue
            r = Shape(c.body).bbox()
            for j in np.flatnonzero((x > r.x0) & (x < r.x1) & (y > r.y0) & (y < r.y1)):
                other = comps[j]
                if j != i and other.body is not None and other.side == c.side and other.core.w * other.core.h < 0.5 * r.w * r.h and point_in(c.body, x[j], y[j]):
                    out[i] = True
                    break
        return out

    # ---- the grid ------------------------------------------------------

    def _draw(self) -> None:
        b, o = self.board, self.o
        area = Rect.around([Rect(*r) for r in self.core_bounds] + [e.bbox() for e in b.edges] + [b.texts[i].rect() for i in self.movable])
        area = (area or Rect(0, 0, 1, 1)).grown(1.0)
        res = max(0.05, (area.w * area.h / MAX_CELLS) ** 0.5)
        self.grid = g = Grid(area, res)
        self.layers: Dict[Surface, Layers] = {}
        surfaces = sorted(set(self.target.values()) | {b.texts[i].surface for i in self.movable})
        moving = set(self.movable)
        outside = self._outside() if any(s.kind == "silk" for s in surfaces) else None
        for n, s in enumerate(surfaces):
            self.progress("Drawing the board...", n / len(surfaces) * 0.2)
            layer = self.layers[s] = Layers(g)
            silk = s.kind == "silk"
            if silk:
                layer.hard |= outside
                for shape, extra in b.openings[s.side]:
                    g.stamp(layer.hard, shape, extra + o.clearance)
                for shape in b.tented_vias[s.side]:
                    if o.avoid_vias:
                        g.stamp(layer.hard, shape, o.clearance)
                    else:
                        g.stamp(layer.soft, shape)
            for shape in b.graphics.get(s, ()):
                g.stamp(layer.hard if silk else layer.soft, shape, o.text_gap if silk else 0.0)
            for i, t in enumerate(b.texts):
                if t.surface == s and i not in moving:
                    if t.margin:
                        g.stamp(layer.hard, Shape(box_points(t.box()[None, :], CORNERS)[0], filled=True), o.text_gap)
                    else:
                        for shape in t.glyphs:
                            g.stamp(layer.hard, shape.placed(t.angle, *t.pos), o.text_gap)
            for i, c in enumerate(b.components):
                if c.side == s.side and c.body is not None and not self.is_container[i]:
                    self._add_body(layer.bodies, c.body, 1)

    def _add_body(self, bodies: np.ndarray, body: np.ndarray, n: int, window: Optional[Window] = None) -> None:
        w = window or Window(self.grid, Shape(body).bbox().grown(2 * self.grid.res))
        mask = np.zeros((w.j1 - w.j0, w.i1 - w.i0), bool)
        if not mask.size:
            return
        g = self.grid
        part = Grid(Rect(0, 0, 1, 1), g.res)
        part.x0, part.y0 = g.x0 + w.i0 * g.res, g.y0 + w.j0 * g.res
        part.ny, part.nx = mask.shape
        part.stamp(mask, Shape(body, filled=True))
        (bodies if window else w.cut(bodies))[mask] += n

    def _outside(self) -> np.ndarray:
        g, out = self.grid, self.grid.empty()
        edges = self.board.edges
        if not edges:
            self.warnings.append("The board has no outline, so texts may end up outside the board.")
            return out
        inside = g.empty()
        g.fill(inside, closed_edges(edges))
        size = Rect.around([e.bbox() for e in edges])
        if inside.sum() * g.res**2 < 0.05 * size.w * size.h:
            self.warnings.append("The board outline is not closed, so texts may end up outside the board.")
        else:
            out |= ~inside
        for e in edges:
            g.stamp(out, e, self.o.edge_clearance)
        return out

    # ---- places --------------------------------------------------------

    def _text_size(self, i: int, scale: float, standing: bool) -> Tuple[float, float]:
        """Width and height of the printed text in its frame."""
        t, box = self.board.texts[i], self.box[i]
        w, h, stroke = self.wanted[i]
        extra = self._stroke(stroke, scale) + 2 * t.margin * scale
        bw = box.w * w / t.size[0] * scale + extra
        bh = box.h * h / t.size[1] * scale + extra
        return (bh, bw) if standing else (bw, bh)

    def _stroke(self, stroke: float, scale: float) -> float:
        return max(stroke * scale, min(stroke, self.o.min_stroke))

    def _scales(self, i: int) -> List[float]:
        o, height = self.o, self.wanted[i][1]
        if not o.allow_shrink:
            return [1.0]
        least = min(1.0, max(o.min_percent / 100, o.min_height / height))
        n = int(np.ceil((1 - least) / SHRINK_STEP - 1e-6))
        return [1.0] + [float(s) for s in np.linspace(1, least, n + 1)[1:]]

    def _directions(self, t: TextItem) -> List[Tuple[float, List[Tuple[bool, float]]]]:
        """Frames to look in; for each whether the text stands in it, and the cost."""
        if t.comp is None:
            frame = frame_of(t.angle)
            return [(frame, [(bool(round((t.angle - frame) / 90) % 2), 0.0)])]
        if self.o.rotation == "horizontal":
            return [(0.0, [(False, 0.0)])]
        c = self.board.components[t.comp]
        lying, standing = (TURNED, 0.0) if self.o.rotation == "along" and c.core.h > 1.2 * c.core.w else (0.0, TURNED)
        ways = [(False, lying), (True, standing)]
        if c.frame:  # a turned component has its text along it, or else level
            return [(c.frame, ways), (0.0, [(False, LEVEL)])]
        return [(0.0, ways)]

    def _core_in(self, t: TextItem, frame: float) -> Tuple[Rect, Tuple[float, float]]:
        """The text's component in a frame, and the point the frame turns about."""
        if t.comp is None:
            x, y = t.box()[:2]
            return Rect(x, y, x, y), (x, y)
        c = self.board.components[t.comp]
        if frame == c.frame:
            return c.core, c.pos
        return Rect(*self.core_bounds[t.comp]), c.pos

    def places(self, i: int, scale: float, under_body: bool = False) -> Optional[Places]:
        t = self.board.texts[i]
        parts = [p for frame, ways in self._directions(t) for p in self._places_in(i, t, frame, ways, scale, under_body)]
        return Places.join(parts) if parts else None

    def _places_in(self, i: int, t: TextItem, frame: float, ways, scale: float, under_body: bool) -> List[Places]:
        o, g = self.o, self.grid
        surface = self.target[i]
        fab = surface.kind == "fab"
        layer = self.layers[surface]
        core, about = self._core_in(t, frame)
        ways = [(standing, cost, *self._text_size(i, scale, standing)) for standing, cost in ways]
        window = Window(g, core.grown(o.max_distance + max(max(w, h) for _, _, w, h in ways) + 2 * g.res), frame, about)
        bodies = window.cut(layer.bodies)
        if (under_body or fab) and t.comp is not None and not self.is_container[t.comp]:
            body = self.board.components[t.comp].body
            if body is not None:
                bodies = bodies.copy()
                self._add_body(bodies, body, -1, window)
        hard = window.totals(window.view(window.cut(layer.hard), outside=True))
        soft, others = (window.totals(window.view(x)) for x in (window.cut(layer.soft), bodies > 0))
        turned_away = t.comp is not None and frame != self.board.components[t.comp].frame
        parts = []
        for standing, way_cost, w, h in ways:
            x, y = self._centres(core, w, h, fab)
            rect = np.column_stack((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            if not frame:
                rect = rect[(rect[:, 0] >= g.x0) & (rect[:, 1] >= g.y0) & (rect[:, 2] <= g.x0 + g.nx * g.res) & (rect[:, 3] <= g.y0 + g.ny * g.res)]
            corners = window.corners(*rect.T)
            free = window.sums(hard, corners) == 0
            on_body = window.sums(others, corners)
            if not fab:
                free &= on_body == 0
            if not free.any():
                continue
            rect, corners = rect[free], tuple(c[free] for c in corners)
            cells = np.maximum((corners[2] - corners[0]) * (corners[3] - corners[1]), 1)
            middle = from_frame((rect[:, :2] + rect[:, 2:]) / 2, frame, about)
            box = np.column_stack((middle, np.full(len(rect), w), np.full(len(rect), h), np.full(len(rect), frame)))
            cost, slot, gap = self._cost(t, core, rect, middle, w, h, fab)
            cost += way_cost + SHRINK * (1 - scale)
            on_soft = window.sums(soft, corners)
            if fab:
                cost += ON_LINE * (on_soft > 0) + OVER_BODY * on_body[free] / cells
            else:
                cost += OVER_VIA * on_soft / cells
            under = np.zeros(len(rect), bool)
            if under_body:
                under = window.sums(window.totals(window.view(window.cut(layer.bodies))), corners) > 0
                cost += UNDER_OWN_BODY * under
            keep = self._spread(middle, cost, FIRST_LOOK)
            if not len(keep):
                continue  # free, but too far away
            doubt = np.zeros(len(rect), bool)
            if t.comp is not None:
                others_near = self._others_near(t, bounds(box[keep]))
                if len(others_near):
                    nearest = distances(box[keep], others_near).min(axis=1)
                    doubt[keep] = nearest < gap[keep] - 0.1
                    cost[keep] += AMBIGUOUS * np.clip((gap[keep] - nearest + 0.3) / 0.6, 0, 1)
            keep = keep[np.argsort(cost[keep], kind="stable")][:MAX_PLACES]
            n = len(keep)
            angle = t.angle if t.comp is None else upright(frame + 90 * standing)
            parts.append(Places(box[keep], cost[keep], np.full(n, angle), np.full(n, scale), slot[keep] + 5 * standing + 10 * turned_away, under[keep], doubt[keep]))
        return parts

    def _centres(self, core: Rect, w: float, h: float, fab: bool) -> Tuple[np.ndarray, np.ndarray]:
        """Middles to try: a raster around the component, symmetric about it, with
        rows and columns that lie right against it."""
        o, res = self.o, self.grid.res
        gap = 0.1 if fab else max(o.clearance, o.text_gap) + 1.5 * res
        reach_x, reach_y = core.w / 2 + o.max_distance + w / 2, core.h / 2 + o.max_distance + h / 2
        step = max(0.1, (4 * reach_x * reach_y / MAX_TRIES) ** 0.5)

        def axis(reach, flush):
            half = np.arange(0, reach + 1e-9, step)
            return np.unique(np.round(np.concatenate((-half, half, (-flush, flush) if flush <= reach else ())), 4))

        x, y = np.meshgrid(axis(reach_x, core.w / 2 + gap + w / 2), axis(reach_y, core.h / 2 + gap + h / 2))
        return core.cx + x.ravel(), core.cy + y.ravel()

    def _cost(self, t: TextItem, core: Rect, rect: np.ndarray, middle: np.ndarray, w, h, fab) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cost, slot and distance from the component; all in the component's frame but ``middle``."""
        moved = np.hypot(*(middle - t.box()[:2]).T)
        if t.comp is None:
            return moved, np.full(len(rect), INSIDE), moved
        cx, cy = (rect[:, 0] + rect[:, 2]) / 2, (rect[:, 1] + rect[:, 3]) / 2
        up, down = core.y0 - rect[:, 3], rect[:, 1] - core.y1
        left, right = core.x0 - rect[:, 2], rect[:, 0] - core.x1
        out = np.stack((up, down, left, right))
        slot = np.where(out.max(axis=0) > 0, out.argmax(axis=0), INSIDE)
        dy, dx = np.maximum(np.maximum(up, down), 0), np.maximum(np.maximum(left, right), 0)
        gap = np.hypot(dx, dy)
        off = np.where(slot < 2, np.abs(cx - core.cx) / (core.w / 2 + w / 2 + 1e-6), np.abs(cy - core.cy) / (core.h / 2 + h / 2 + 1e-6))
        off = np.where(slot == INSIDE, np.hypot((cx - core.cx) / (core.w + 1e-6), (cy - core.cy) / (core.h + 1e-6)), off)
        side = np.array((*SIDE_COST[self.o.preferred], 0.6))
        if fab:  # on the component is where a value is looked for
            side[INSIDE] = 0.0
        cost = gap + ALIGN * np.minimum(off, 1.5) + DIAGONAL * ((dx > 0) & (dy > 0)) + side[slot] + MOVED * np.minimum(moved, 10)
        cost[gap > self.o.max_distance + 1e-6] = np.inf
        return cost, slot, gap

    def _others_near(self, t: TextItem, places: np.ndarray) -> np.ndarray:
        """Components on the text's side that may be nearer to a place than its own."""
        c, d = self.core_bounds, self.o.max_distance
        (x0, y0), (x1, y1) = places[:, :2].min(axis=0) - d, places[:, 2:].max(axis=0) + d
        near = (c[:, 0] < x1) & (c[:, 2] > x0) & (c[:, 1] < y1) & (c[:, 3] > y0) & ~self.is_container & (self.sides == t.surface.side)
        near[t.comp] = False
        return self.cores[near]

    @staticmethod
    def _spread(middle: np.ndarray, cost: np.ndarray, most: int) -> np.ndarray:
        """The best places, but only the best of each small area, so that
        the list does not run out when a neighbour takes one spot."""
        cell = np.floor(middle / 0.3).astype(np.int64)
        key = cell[:, 0] * 1_000_003 + cell[:, 1]
        order = np.argsort(cost, kind="stable")
        order = order[np.isfinite(cost[order])]
        _, first = np.unique(key[order], return_index=True)
        return order[np.sort(first)][:most]

    # ---- choosing ------------------------------------------------------

    def solve(self) -> Result:
        result = Result({}, self.skipped, warnings=self.warnings)
        touching = self._touching_now()
        result.before = len(touching)
        todo = list(self.movable)
        self.fixed: Dict[int, np.ndarray] = {}
        if self.o.keep_good:
            for i in self.movable:
                if i not in touching and self.target[i] == self.board.texts[i].surface and self._right_size(i):
                    self.fixed[i] = self.board.texts[i].box()
                    result.placements[i] = self._kept(i)
            todo = [i for i in todo if i not in self.fixed]
        self.now = {i: self.board.texts[i].box() for i in todo}
        self.free: Dict[int, List[Places]] = {}
        self.level: Dict[int, int] = {}
        for n, i in enumerate(todo):
            if n % 20 == 0:
                self.progress("Looking for free places...", 0.2 + 0.4 * n / len(todo))
                if self.cancelled():
                    result.cancelled = True
                    return result
            self.level[i] = 0
            first = self.places(i, 1.0)
            self.free[i] = [first] if first is not None else []
        self.group = self._groups(todo)
        self.choice: Dict[int, Optional[int]] = {i: None for i in todo}
        self._refresh(todo)
        failed = self._assign(todo, sweeps=SWEEPS)
        rounds = 0
        while failed and not self.cancelled():
            rounds += 1
            self.progress(f"Making room for {len(failed)} text(s)...", min(0.6 + 0.04 * rounds, 0.95))
            grown = self._shrink(failed)
            if not grown:
                break
            self._refresh(grown)
            failed = self._assign(sorted(set(failed) | grown), sweeps=4)
        if self.cancelled():
            result.cancelled = True
            return result
        self._clarify(todo)
        if self.o.uniform != "off":
            self._same_size()
        self._settle(todo)
        for i in todo:
            result.placements[i] = self._placement(i)
        result.after = self._touching_after(result)
        self.progress("Done", 1.0)
        return result

    def _right_size(self, i: int) -> bool:
        return not self.o.set_size or np.allclose(self.wanted[i], (*self.board.texts[i].size, self.board.texts[i].stroke), atol=1e-4)

    def _kept(self, i: int) -> Placement:
        t = self.board.texts[i]
        return Placement("kept", t.box(), t.angle, t.size, t.stroke, t.surface)

    def _touching_now(self) -> Set[int]:
        """Texts that touch something, or another text, where they are."""
        out = {i for i in self.movable if self._blocked(self.board.texts[i].surface, self.board.texts[i].box())}
        by_surface = defaultdict(list)
        for i in self.movable:
            by_surface[self.board.texts[i].surface].append(i)
        for ids in by_surface.values():
            for i, j in close_pairs(np.array([self.board.texts[i].box() for i in ids]), 0.0):
                out |= {ids[i], ids[j]}
        return out

    def _blocked(self, surface: Surface, box: np.ndarray) -> bool:
        """Whether a text there touches something. Half a cell is forgiven (two
        if turned, where the grid is coarser), or a text right against its limit would
        fail for rounding."""
        layer, (x, y, w, h, frame) = self.layers[surface], box
        less = self.grid.res * (4 if frame else 1)
        w, h = max(w - less, 0.01), max(h - less, 0.01)
        window = Window(self.grid, Rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2), frame, (x, y))
        layers = (layer.hard, layer.bodies) if surface.kind == "silk" else (layer.hard,)
        return any(window.view(window.cut(part)).any() for part in layers)

    def _touching_after(self, result: Result) -> int:
        by_surface = defaultdict(list)
        touching = set()
        for i, p in result.placements.items():
            if p.status == "hidden":
                continue
            by_surface[p.surface].append(i)
            if p.status == "unplaced" and self._blocked(p.surface, p.box):
                touching.add(i)
        for ids in by_surface.values():
            for a, b in close_pairs(np.array([result.placements[i].box for i in ids]), 0.0):
                touching |= {ids[a], ids[b]}
        return len(touching)

    def _groups(self, todo) -> Dict[int, List[int]]:
        """Texts of like components close by, which should look alike."""
        like = defaultdict(list)
        for i in todo:
            t = self.board.texts[i]
            if t.comp is not None:
                c = self.board.components[t.comp]
                like[(c.lib, round(c.angle) % 360, t.kind, self.target[i])].append(i)
        out = {}
        for ids in like.values():
            if len(ids) < 2:
                continue
            pos = np.array([self.board.components[self.board.texts[i].comp].pos for i in ids])
            for n, i in enumerate(ids):
                near = np.hypot(*(pos - pos[n]).T) <= NEIGHBOUR_REACH
                near[n] = False
                if near.any():
                    out[i] = [ids[k] for k in np.flatnonzero(near)]
        return out

    def _refresh(self, changed) -> None:
        """Joins the places of the changed texts and finds who can meet whom."""
        if not hasattr(self, "all"):
            self.all: Dict[int, Optional[Places]] = {}
            self.reach: Dict[int, np.ndarray] = {}
        for i in changed:
            p = self.all[i] = Places.join(self.free[i]) if self.free[i] else None
            r = bounds(self.now[i][None, :] if p is None else np.vstack((p.box, self.now[i])))
            self.reach[i] = np.concatenate((r[:, :2].min(axis=0), r[:, 2:].max(axis=0)))
        self.ids = list(self.all)
        reach = np.array([self.reach[i] for i in self.ids]).reshape(-1, 4)
        reach = np.column_stack(((reach[:, :2] + reach[:, 2:]) / 2, reach[:, 2:] - reach[:, :2], np.zeros(len(reach))))
        surface = np.array([list(self.layers).index(self.target[i]) for i in self.ids])
        fixed = {s: np.array([r for i, r in self.fixed.items() if self.target[i] == s]).reshape(-1, 5) for s in self.layers}
        if not hasattr(self, "near"):
            self.near: Dict[int, List[int]] = {}
            self.still: Dict[int, np.ndarray] = {}
        for n, i in enumerate(self.ids):
            hit = overlaps(reach[n : n + 1], reach, self.o.text_gap)[0] & (surface == surface[n])
            hit[n] = False
            self.near[i] = [self.ids[k] for k in np.flatnonzero(hit)]
            f = fixed[self.target[i]]
            self.still[i] = f[overlaps(reach[n : n + 1], f, self.o.text_gap)[0]] if len(f) else f

    def _box(self, i: int) -> Optional[np.ndarray]:
        c = self.choice[i]
        return None if c is None else self.all[i].box[c]

    def _against(self, i: int) -> Tuple[np.ndarray, List[int], np.ndarray]:
        """Overlaps of i's places with the neighbours' chosen ones, whose they
        are, and with texts that never move."""
        box = self.all[i].box
        ids = [j for j in self.near[i] if self.choice[j] is not None]
        others = np.array([self._box(j) for j in ids]).reshape(-1, 5)
        fixed = overlaps(box, self.still[i], self.o.text_gap).any(axis=1) if len(self.still[i]) else np.zeros(len(box), bool)
        return overlaps(box, others, self.o.text_gap), ids, fixed

    def _likes(self, i: int) -> np.ndarray:
        """Cost of not doing as like neighbours do."""
        slots = Counter(int(self.all[j].slot[self.choice[j]]) for j in self.group.get(i, ()) if self.choice.get(j) is not None)
        places = self.all[i]
        if not slots:
            return np.zeros(len(places))
        n = sum(slots.values())
        share = np.zeros(15)
        for s, k in slots.items():
            share[s] = k / n
        return UNLIKE_NEIGHBOURS * (1 - share[places.slot])

    def _left_behind(self, i: int) -> np.ndarray:
        """Cost of printing over a neighbour that found no place and stays."""
        stay = [self.now[j] for j in self.near[i]
                if self.choice[j] is None and self.all[j] is None and self.o.no_room == "leave" and self.target[j] == self.board.texts[j].surface]
        if not stay:
            return np.zeros(len(self.all[i]))
        return 3.0 * overlaps(self.all[i].box, np.array(stay), 0.0).sum(axis=1)

    def _assign(self, todo, sweeps: int) -> List[int]:
        """Chooses places. Returns the texts left without one."""
        todo = [i for i in todo if self.all[i] is not None]
        order = sorted(todo, key=lambda i: (len(self.all[i]), i))
        price = 1.0
        for sweep in range(sweeps):
            self.progress("Choosing places...", 0.6)
            changed = False
            clashes = 0
            for i in order:
                hit, _, fixed = self._against(i)
                n = hit.sum(axis=1)
                cost = self.all[i].cost + price * n + self._likes(i) + self._left_behind(i)
                cost[fixed] = np.inf
                best = int(cost.argmin())
                best = best if np.isfinite(cost[best]) else None
                changed |= best != self.choice[i]
                self.choice[i] = best
                clashes += best is not None and n[best] > 0
            if self.cancelled() or (not changed and not clashes):
                break
            price *= 1.7
        return self._untangle(order)

    def _clash_free(self, i: int, but: Tuple[int, ...] = (), also: Optional[np.ndarray] = None) -> Optional[int]:
        """Cheapest place of i that meets no text (``but`` some, ``also`` this box)."""
        if self.all[i] is None:
            return None
        hit, ids, fixed = self._against(i)
        count = [k for k, j in enumerate(ids) if j not in but]
        bad = fixed | (hit[:, count].any(axis=1) if count else False)
        if also is not None:
            bad = bad | overlaps(self.all[i].box, also[None, :], self.o.text_gap)[:, 0]
        if bad.all():
            return None
        return int(np.where(bad, np.inf, self.all[i].cost + self._likes(i)).argmin())

    def _untangle(self, todo) -> List[int]:
        """Resolves what still overlaps; whoever finds nothing goes without."""
        clashing = []
        for i in todo:
            if self.choice[i] is None:
                clashing.append(i)
                continue
            hit, _, _ = self._against(i)
            if hit[self.choice[i]].any():
                clashing.append(i)
        # texts with the fewest places keep theirs
        for i in sorted(clashing, key=lambda i: -len(self.all[i])):
            if self.choice[i] is not None and not self._against(i)[0][self.choice[i]].any():
                continue
            self.choice[i] = self._clash_free(i)
        left = [i for i in clashing if self.choice[i] is None]
        return [i for i in left if not self._push_in(i)] + [i for i in self.ids if self.all[i] is None and i in self.choice and self._can_shrink(i)]

    def _push_in(self, i: int) -> bool:
        """Takes a place of up to two neighbours that can go elsewhere."""
        places = self.all[i]
        c = self._clash_free(i)
        if c is not None:
            self.choice[i] = c
            return True
        hit, ids, fixed = self._against(i)
        n = np.where(fixed, 99, hit.sum(axis=1))
        tries = np.flatnonzero(n <= 2)
        for c in tries[np.argsort(places.cost[tries] + 2 * n[tries])][:40]:
            others = [ids[k] for k in np.flatnonzero(hit[c])]
            before = {j: self.choice[j] for j in others}
            for j in others:
                self.choice[j] = None
            self.choice[i] = int(c)
            for j in others:
                self.choice[j] = self._clash_free(j)
                if self.choice[j] is None:
                    break
            else:
                return True
            self.choice[i] = None
            self.choice.update(before)
        return False

    def _can_shrink(self, i: int) -> bool:
        return self.level[i] < len(self._levels(i)) - 1

    def _levels(self, i: int) -> List[Tuple[float, bool]]:
        """Sizes to try in turn, and at last under the component."""
        scales = [(s, False) for s in self._scales(i)]
        silk = self.target[i].kind == "silk"
        if self.o.allow_under_body and silk and self.board.texts[i].comp is not None:
            scales += [(s, True) for s in (1.0, scales[-1][0])]
        return scales

    def _shrink(self, failed) -> Set[int]:
        """The next smaller size for the failed texts, or for those in their way."""
        grown = set()

        def smaller(i):
            if i in grown or not self._can_shrink(i):
                return False
            self.level[i] += 1
            more = self.places(i, *self._levels(i)[self.level[i]])
            if more is not None:
                self.free[i].append(more)
            grown.add(i)
            return True

        for i in failed:
            if smaller(i) or self.all[i] is None:
                continue
            hit, ids, _ = self._against(i)
            for k in np.argsort(-hit.sum(axis=0))[:3]:
                if hit[:, k].any():
                    smaller(ids[k])
        return grown

    def _clarify(self, todo) -> None:
        """A smaller text beside its component is better than one that seems
        to belong to another."""
        unclear = [i for i in todo if self.choice[i] is not None and self.all[i].doubt[self.choice[i]] and self._can_shrink(i)]
        for i in unclear:
            for scale, under_body in self._levels(i)[self.level[i] + 1 :]:
                more = None if under_body else self.places(i, scale)
                if more is not None:
                    self.free[i].append(more)
        if unclear:
            self._refresh(unclear)
            self._settle(unclear)

    def _same_size(self) -> None:
        """Brings all texts of a group down to the smallest among them."""
        groups = defaultdict(list)
        for i, c in self.choice.items():
            if c is not None:
                t = self.board.texts[i]
                lib = self.board.components[t.comp].lib if t.comp is not None else ""
                groups[(t.kind, self.target[i].kind, lib if self.o.uniform == "type" else "")].append(i)
        for ids in groups.values():
            height = {i: self.wanted[i][1] * self.all[i].scale[self.choice[i]] for i in ids}
            least = min(height.values())
            for i in ids:
                if height[i] <= least + 1e-6:
                    continue
                scale = least / self.wanted[i][1]
                old, k = self.all[i], self.choice[i]
                more = self.places(i, scale, bool(old.under[k]))
                # where it is now, smaller, is free in any case
                box = old.box[k].copy()
                box[2:4] = self._text_size(i, scale, bool(old.slot[k] // 5 == 1))
                here = Places(box[None, :], old.cost[k : k + 1] + 1.0, old.angle[k : k + 1], np.array([scale]), old.slot[k : k + 1], old.under[k : k + 1], old.doubt[k : k + 1])
                self.free[i] = [here] + ([more] if more is not None else [])
                self.all[i] = Places.join(self.free[i])
                self.choice[i] = 0
                best = self._clash_free(i)
                self.choice[i] = 0 if best is None else best

    def _settle(self, todo) -> None:
        """Lets every text take a better place that has become free, its own
        larger sizes first."""
        for _ in range(3):
            changed = False
            for i in todo:
                if self.choice[i] is None:
                    self.choice[i] = self._clash_free(i)
                    changed |= self.choice[i] is not None
                    continue
                best = self._clash_free(i)
                if best is not None and best != self.choice[i]:
                    self.choice[i] = best
                    changed = True
            if not changed:
                break

    def _placement(self, i: int) -> Placement:
        t, c = self.board.texts[i], self.choice[i]
        if c is None:
            smallest = self.wanted[i][1] * self._scales(i)[-1]
            reason = f"no free place within {self.o.max_distance:g} mm at {smallest:.2f} mm height"
            status = "hidden" if self.o.no_room == "hide" and t.kind in ("reference", "value", "field") else "unplaced"
            return Placement(status, t.box(), t.angle, t.size, t.stroke, t.surface, reason=reason)
        p = self.all[i]
        scale = float(p.scale[c])
        w, h, stroke = self.wanted[i]
        return Placement("placed", p.box[c].copy(), float(p.angle[c]), (w * scale, h * scale),
                         self._stroke(stroke, scale), self.target[i], shrunk=scale, under_body=bool(p.under[c]),
                         reason="nearer to another component than to its own" if p.doubt[c] else "")


def box_shape(r: Rect) -> Shape:
    return Shape(np.array([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]), filled=True)


def close_pairs(boxes: np.ndarray, gap: float) -> List[Tuple[int, int]]:
    """Index pairs of boxes that overlap."""
    if len(boxes) < 2:
        return []
    r = bounds(boxes)
    order = np.argsort(r[:, 0])
    left = r[order, 0]
    out = []
    for n, i in enumerate(order[:-1]):
        near = order[n + 1 : np.searchsorted(left, r[i, 2] + gap)]
        if len(near):
            out += [(int(i), int(j)) for j in near[overlaps(boxes[i : i + 1], boxes[near], gap)[0]]]
    return out


def closed_edges(edges: List[Shape], tolerance: float = 0.05) -> np.ndarray:
    """The outline's lines, with ends that almost meet joined."""
    ends = [(k, e) for k, s in enumerate(edges) if not s.filled and len(s.pts) > 1 for e in (0, -1)]
    pts = [s.pts.copy() for s in edges]
    if ends:
        at = np.array([pts[k][e] for k, e in ends])
        for n, (k, e) in enumerate(ends):
            d = np.hypot(*(at - at[n]).T)
            first = int(np.flatnonzero(d <= tolerance)[0])
            pts[k][e] = at[first]
    return np.vstack([Shape(p, filled=s.filled, holes=s.holes).segments() for p, s in zip(pts, edges)])


def place(board: Board, options: Options, progress=lambda text, part: None, cancelled=lambda: False) -> Result:
    return Placer(board, options, progress, cancelled).solve()
