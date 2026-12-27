"""Shapes and the occupancy grid. Millimetres, y down, KiCad's angles
(degrees, counter-clockwise on the screen). Needs numpy only."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np


class Rect(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    def grown(self, d: float) -> "Rect":
        return Rect(self.x0 - d, self.y0 - d, self.x1 + d, self.y1 + d)

    def overlaps(self, o: "Rect") -> bool:
        return self.x0 < o.x1 and o.x0 < self.x1 and self.y0 < o.y1 and o.y0 < self.y1

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    @staticmethod
    def around(rects: Iterable["Rect"]) -> Optional["Rect"]:
        rects = list(rects)
        if not rects:
            return None
        a = np.array(rects)
        return Rect(a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max())


def rotate(pts: np.ndarray, degrees: float) -> np.ndarray:
    """Rotates points about the origin the way KiCad does."""
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    return np.column_stack((pts[:, 0] * c + pts[:, 1] * s, -pts[:, 0] * s + pts[:, 1] * c))


@dataclass
class Shape:
    """A line (one or more points) of width 2 * radius, or a filled outline
    with holes whose border is that wide."""

    pts: np.ndarray
    radius: float = 0.0
    filled: bool = False
    holes: Sequence[np.ndarray] = field(default_factory=tuple)

    def __post_init__(self):
        self.pts = np.asarray(self.pts, dtype=float).reshape(-1, 2)
        self.holes = tuple(np.asarray(h, dtype=float).reshape(-1, 2) for h in self.holes)

    def bbox(self) -> Rect:
        lo, hi = self.pts.min(axis=0), self.pts.max(axis=0)
        return Rect(lo[0], lo[1], hi[0], hi[1]).grown(self.radius)

    def segments(self) -> np.ndarray:
        """All borders as rows of x0, y0, x1, y1."""
        if len(self.pts) == 1:
            return np.hstack((self.pts, self.pts))
        if not self.filled:
            return np.hstack((self.pts[:-1], self.pts[1:]))
        return np.vstack([np.hstack((r, np.roll(r, -1, axis=0))) for r in (self.pts, *self.holes)])

    def placed(self, degrees: float = 0.0, dx: float = 0.0, dy: float = 0.0, sx: float = 1.0, sy: float = 1.0,
               radius: Optional[float] = None) -> "Shape":
        """Scaled, rotated about the origin and moved."""
        def go(p):
            return rotate(p * (sx, sy), degrees) + (dx, dy)

        return Shape(go(self.pts), self.radius if radius is None else radius, self.filled, [go(h) for h in self.holes])


def arc_points(start, mid, end, tolerance: float = 0.01) -> np.ndarray:
    """An arc through three points as a line."""
    (ax, ay), (bx, by), (cx, cy) = start, mid, end
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return np.array([start, end], dtype=float)
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    t0, tm, t1 = (math.atan2(y - uy, x - ux) for x, y in (start, mid, end))
    sweep = (t1 - t0) % (2 * math.pi)
    if (tm - t0) % (2 * math.pi) > sweep:
        sweep -= 2 * math.pi
    t = t0 + np.linspace(0, sweep, _steps(r, sweep, tolerance) + 1)
    pts = np.column_stack((ux + r * np.cos(t), uy + r * np.sin(t)))
    pts[0], pts[-1] = start, end
    return pts


def circle_points(cx: float, cy: float, r: float, tolerance: float = 0.01) -> np.ndarray:
    n = max(8, _steps(r, 2 * math.pi, tolerance))
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.column_stack((cx + r * np.cos(t), cy + r * np.sin(t)))


def _steps(r: float, sweep: float, tolerance: float) -> int:
    if r <= tolerance:
        return 2
    return max(2, int(math.ceil(abs(sweep) / (2 * math.acos(1 - tolerance / r)))))


def hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull (Andrew's monotone chain)."""
    p = np.unique(np.round(pts, 4), axis=0)
    if len(p) < 3:
        return p

    def half(points):
        out: List[np.ndarray] = []
        for q in points:
            while len(out) > 1:
                a, b = out[-2], out[-1]
                if (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) > 0:
                    break
                out.pop()
            out.append(q)
        return out[:-1]

    return np.array(half(p) + half(p[::-1]))


def point_in(outline: np.ndarray, x: float, y: float) -> bool:
    a, b = outline, np.roll(outline, -1, axis=0)
    across = (a[:, 1] > y) != (b[:, 1] > y)
    if not across.any():
        return False
    a, b = a[across], b[across]
    return bool(np.count_nonzero(x < a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])) % 2)


class Grid:
    """Square cells over an area. A cell is marked when a shape may touch it,
    so free cells are free for certain."""

    def __init__(self, area: Rect, res: float):
        self.x0, self.y0, self.res = area.x0, area.y0, res
        self.nx = max(1, int(math.ceil(area.w / res)))
        self.ny = max(1, int(math.ceil(area.h / res)))
        self.half_diagonal = res * math.sqrt(0.5)

    def empty(self, dtype=bool) -> np.ndarray:
        return np.zeros((self.ny, self.nx), dtype)

    def window(self, r: Rect) -> Tuple[int, int, int, int]:
        """Cell range ix0, iy0, ix1, iy1 that covers the rectangle, clipped to the grid."""
        def clip(v, n):
            return min(max(v, 0), n)

        return (clip(math.floor((r.x0 - self.x0) / self.res), self.nx), clip(math.floor((r.y0 - self.y0) / self.res), self.ny),
                clip(math.ceil((r.x1 - self.x0) / self.res), self.nx), clip(math.ceil((r.y1 - self.y0) / self.res), self.ny))

    def stamp(self, mask: np.ndarray, shape: Shape, grow: float = 0.0) -> None:
        """Marks all cells closer than ``grow`` to the shape."""
        reach = max(0.0, shape.radius + grow) + self.half_diagonal
        segments = shape.segments()
        for ax, ay, bx, by in segments.tolist():
            self._stamp_segment(mask, ax, ay, bx, by, reach)
        if shape.filled:
            self.fill(mask, segments)

    def _stamp_segment(self, mask, ax, ay, bx, by, reach) -> None:
        i0, j0, i1, j1 = self.window(Rect(min(ax, bx) - reach, min(ay, by) - reach, max(ax, bx) + reach, max(ay, by) + reach))
        if i0 >= i1 or j0 >= j1:
            return
        x = self.x0 + (np.arange(i0, i1) + 0.5) * self.res - ax
        y = (self.y0 + (np.arange(j0, j1) + 0.5) * self.res - ay)[:, None]
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        if length2 > 0:
            t = np.minimum(np.maximum((x * dx + y * dy) / length2, 0), 1)
            x, y = x - t * dx, y - t * dy
        mask[j0:j1, i0:i1] |= x * x + y * y <= reach * reach

    def fill(self, mask: np.ndarray, segments: np.ndarray) -> None:
        """Marks the cells whose centre is inside the closed outlines (even-odd)."""
        s = segments[segments[:, 1] != segments[:, 3]]
        if not len(s):
            return
        # rows whose middle each line crosses
        lo, hi = np.minimum(s[:, 1], s[:, 3]), np.maximum(s[:, 1], s[:, 3])
        first = np.maximum(np.ceil((lo - self.y0) / self.res - 0.5).astype(int), 0)
        last = np.minimum(np.ceil((hi - self.y0) / self.res - 0.5).astype(int), self.ny)
        n = np.maximum(last - first, 0)
        if not n.sum():
            return
        k = np.repeat(np.arange(len(s)), n)
        row = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + first[k]
        y = self.y0 + (row + 0.5) * self.res
        x = s[k, 0] + (y - s[k, 1]) * (s[k, 2] - s[k, 0]) / (s[k, 3] - s[k, 1])
        cell = np.minimum(np.maximum(np.ceil((x - self.x0) / self.res - 0.5).astype(int), 0), self.nx)
        j0, j1, i0, i1 = row.min(), row.max() + 1, cell.min(), cell.max()
        # a cell is inside after an odd number of crossings to its left
        width = i1 - i0 + 1
        crossings = np.bincount((row - j0) * width + cell - i0, minlength=(j1 - j0) * width).reshape(j1 - j0, width)
        mask[j0:j1, i0:i1] |= (np.cumsum(crossings, axis=1)[:, :-1] & 1).astype(bool)


class Window:
    """Sums of grid layers over many rectangles at once, near one place. The
    rectangles, and the area, may lie in a frame turned about a point."""

    def __init__(self, grid: Grid, area: Rect, frame: float = 0.0, about: Tuple[float, float] = (0.0, 0.0)):
        self.grid, self.frame, self.about = grid, frame, about
        if frame:
            self.x0, self.y0 = area.x0, area.y0
            self.shape = (int(math.ceil(area.h / grid.res)) + 1, int(math.ceil(area.w / grid.res)) + 1)
            box = np.array([(area.x0, area.y0), (area.x1, area.y0), (area.x1, area.y1), (area.x0, area.y1)])
            area = Shape(from_frame(box, frame, about)).bbox().grown(2 * grid.res)
        self.i0, self.j0, self.i1, self.j1 = grid.window(area)
        if not frame:
            self.x0, self.y0 = grid.x0 + self.i0 * grid.res, grid.y0 + self.j0 * grid.res
            self.shape = (self.j1 - self.j0, self.i1 - self.i0)
        self._cells = None

    def cut(self, layer: np.ndarray) -> np.ndarray:
        """The part of a layer around the window, as it lies on the grid."""
        return layer[self.j0:self.j1, self.i0:self.i1]

    def view(self, part: np.ndarray, outside: bool = False) -> np.ndarray:
        """Marked cells of a part from ``cut``, in the window's frame. A turned
        cell counts as marked if the part is, at its middle or a corner."""
        if not self.frame:
            return part
        if self._cells is None:
            res, g = self.grid.res, self.grid
            x, y = np.meshgrid(self.x0 + np.arange(self.shape[1] + 1) * res, self.y0 + np.arange(self.shape[0] + 1) * res)
            self._cells = []
            for d in (0.0, res / 2):
                at = from_frame(np.column_stack((x.ravel() + d, y.ravel() + d)), self.frame, self.about)
                i, j = (np.floor((at[:, k] - o) / res).astype(int) - n for k, o, n in ((0, g.x0, self.i0), (1, g.y0, self.j0)))
                away = (i < 0) | (j < 0) | (i >= self.i1 - self.i0) | (j >= self.j1 - self.j0)
                self._cells.append((np.where(away, 0, i), np.where(away, 0, j), away))
        ny, nx = self.shape
        if not part.size:
            return np.full(self.shape, outside)
        corner, middle = (np.where(away, outside, part[j, i] > 0).reshape(ny + 1, nx + 1) for i, j, away in self._cells)
        return corner[:-1, :-1] | corner[:-1, 1:] | corner[1:, :-1] | corner[1:, 1:] | middle[:-1, :-1]

    def corners(self, x0, y0, x1, y1):
        """Cell ranges of the rectangles (arrays); parts outside the window are dropped."""
        res, (ny, nx), eps = self.grid.res, self.shape, 1e-6

        def cell(v, origin, up, n):
            c = np.ceil((v - origin) / res - eps) if up else np.floor((v - origin) / res + eps)
            return np.minimum(np.maximum(c.astype(int), 0), n)

        return cell(x0, self.x0, False, nx), cell(y0, self.y0, False, ny), cell(x1, self.x0, True, nx), cell(y1, self.y0, True, ny)

    @staticmethod
    def totals(cells: np.ndarray) -> Optional[np.ndarray]:
        """Running sums of a layer, for ``sums``. None if it is empty here."""
        if not cells.any():
            return None
        total = np.zeros((cells.shape[0] + 1, cells.shape[1] + 1), np.int32)
        np.cumsum(cells, axis=0, dtype=np.int32, out=total[1:, 1:])
        np.cumsum(total[1:, 1:], axis=1, out=total[1:, 1:])
        return total

    @staticmethod
    def sums(total: Optional[np.ndarray], corners) -> np.ndarray:
        """Number of marked cells in each rectangle."""
        a, b, c, d = corners
        if total is None:
            return np.zeros(len(a), np.int32)
        return total[d, c] - total[b, c] - total[d, a] + total[b, a]


# ---- boxes: rows of cx, cy, width, height, frame ------------------------
# A box lies in a frame turned by less than 45 degrees either way, so a text
# standing upright in it has width and height swapped.


def frame_of(angle: float) -> float:
    """The angle in (-45, 45] of the frame that an item turned by ``angle`` is square to."""
    f = angle % 90
    f = f - 90 if f > 45 else f
    return 0.0 if abs(f) < 0.5 else f


def to_frame(pts: np.ndarray, frame: float, about) -> np.ndarray:
    return rotate(np.asarray(pts, float) - about, -frame) + about if frame else np.asarray(pts, float)


def from_frame(pts: np.ndarray, frame: float, about) -> np.ndarray:
    return rotate(np.asarray(pts, float) - about, frame) + about if frame else np.asarray(pts, float)


def box_points(boxes: np.ndarray, at: np.ndarray) -> np.ndarray:
    """n x k x 2: the points ``at`` (in half widths and heights) of each box."""
    a = np.radians(boxes[:, 4])[:, None]
    c, s = np.cos(a), np.sin(a)
    x, y = at[:, 0] * boxes[:, 2:3] / 2, at[:, 1] * boxes[:, 3:4] / 2
    return np.stack((boxes[:, 0:1] + x * c + y * s, boxes[:, 1:2] - x * s + y * c), axis=-1)


CORNERS = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
RIM = np.array([(x, y) for x in (-1, -0.5, 0, 0.5, 1) for y in (-1, 0, 1)], float)


def bounds(boxes: np.ndarray) -> np.ndarray:
    """x0, y0, x1, y1 around each box."""
    p = box_points(boxes, CORNERS)
    return np.concatenate((p.min(axis=1), p.max(axis=1)), axis=1)


def overlaps(a: np.ndarray, b: np.ndarray, gap: float) -> np.ndarray:
    """n x m: boxes that are closer to each other than the gap."""
    g = gap - 1e-6
    p, q = bounds(a)[:, None, :], bounds(b)[None, :, :]
    hit = (p[..., 0] < q[..., 2] + g) & (q[..., 0] < p[..., 2] + g) & (p[..., 1] < q[..., 3] + g) & (q[..., 1] < p[..., 3] + g)
    turned = hit & ((a[:, 4] != 0)[:, None] | (b[:, 4] != 0)[None, :])
    if turned.any():
        i, j = np.nonzero(turned)
        hit[i, j] = _overlap_turned(a[i], b[j], g)
    return hit


def _overlap_turned(a: np.ndarray, b: np.ndarray, gap: float) -> np.ndarray:
    """Pairwise, by looking for an axis that separates them."""
    d = b[:, :2] - a[:, :2]
    hit = np.ones(len(a), bool)
    for own in (a, b):
        t = np.radians(own[:, 4])
        for ux, uy in ((np.cos(t), -np.sin(t)), (np.sin(t), np.cos(t))):
            reach = gap
            for box in (a, b):
                r = np.radians(box[:, 4])
                reach = reach + (box[:, 2] * np.abs(ux * np.cos(r) - uy * np.sin(r)) + box[:, 3] * np.abs(ux * np.sin(r) + uy * np.cos(r))) / 2
            hit &= np.abs(d[:, 0] * ux + d[:, 1] * uy) < reach
    return hit


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """n x m: between boxes. Measured from points on their rims when one is turned."""
    if not (a[:, 4].any() or b[:, 4].any()):
        d = np.abs(a[:, None, :2] - b[None, :, :2]) - (a[:, None, 2:4] + b[None, :, 2:4]) / 2
        return np.hypot(np.maximum(d[..., 0], 0), np.maximum(d[..., 1], 0))
    return np.minimum(_from_points(box_points(a, RIM), b), _from_points(box_points(b, RIM), a).T)


def _from_points(pts: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """n x m: least distance of n sets of points to m boxes."""
    d = pts[:, None, :, :] - boxes[None, :, None, :2]
    t = np.radians(boxes[:, 4])[None, :, None]
    x = np.abs(d[..., 0] * np.cos(t) - d[..., 1] * np.sin(t)) - boxes[None, :, 2:3] / 2
    y = np.abs(d[..., 0] * np.sin(t) + d[..., 1] * np.cos(t)) - boxes[None, :, 3:4] / 2
    return np.hypot(np.maximum(x, 0), np.maximum(y, 0)).min(axis=2)
