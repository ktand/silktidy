"""The board with its texts, drawn in the window. Drag to pan, wheel to zoom."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, List, Optional, Tuple

import numpy as np
import wx

from .geometry import Rect, Shape
from .model import Board, Placement, Result, Surface, TextItem

BACKGROUND = (24, 48, 38)
BODY = (38, 72, 57)
VIA = (52, 94, 74)
PAD = (176, 141, 60)
GRAPHICS = (150, 158, 155)
EDGE = (222, 206, 84)
FIXED = (168, 172, 176)
MOVED = (255, 255, 255)
SMALLER = (240, 170, 245)
CHECK = (255, 176, 72)
NO_ROOM = (255, 96, 88)
CHOSEN = (90, 190, 255)


def final_glyphs(t: TextItem, p: Placement) -> List[Shape]:
    """The letters where the text is going."""
    if p.status != "placed":
        return [g.placed(t.angle, *t.pos) for g in t.glyphs]
    box, sx, sy = t.local_box(), p.size[0] / t.size[0], p.size[1] / t.size[1]
    out = []
    for g in t.glyphs:
        middle = Shape(g.pts - (box.cx, box.cy), g.radius, g.filled, [h - (box.cx, box.cy) for h in g.holes])
        out.append(middle.placed(p.angle, *p.center, sx, sy, radius=g.radius if g.filled else p.stroke / 2))
    return out


def colour(p: Placement) -> Tuple[int, int, int]:
    if p.status in ("unplaced", "hidden"):
        return NO_ROOM
    if p.reason or p.under_body:
        return CHECK
    return SMALLER if p.shrunk < 0.999 else MOVED


class Preview(wx.Panel):
    def __init__(self, parent, on_pick: Callable[[int], None]):
        super().__init__(parent, size=(700, 560), style=wx.BORDER_SIMPLE | wx.WANTS_CHARS)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.on_pick = on_pick
        self.board: Optional[Board] = None
        self.result: Optional[Result] = None
        self.surface = Surface("F", "silk")
        self.before = False
        self.chosen: Optional[int] = None
        self.scale, self.origin = 1.0, (0.0, 0.0)
        self.fitted = True
        self.drag = None
        self.still: list = []  # the board: (colour, line width or None, shapes)
        self.moving: list = []
        self.paths: dict = {}
        self.Bind(wx.EVT_PAINT, self._paint)
        self.Bind(wx.EVT_SIZE, self._size)
        self.Bind(wx.EVT_MOUSEWHEEL, self._wheel)
        self.Bind(wx.EVT_LEFT_DOWN, self._down)
        self.Bind(wx.EVT_LEFT_UP, self._up)
        self.Bind(wx.EVT_MOTION, self._motion)
        self.Bind(wx.EVT_LEFT_DCLICK, lambda e: self.fit())
        self.Bind(wx.EVT_MOUSE_CAPTURE_LOST, lambda e: setattr(self, "drag", None))

    # ---- content -------------------------------------------------------

    def show_board(self, board: Board) -> None:
        self.board, self.result, self.chosen = board, None, None
        self._collect_still()
        self._collect_moving()
        self.fit()

    def show_result(self, result: Optional[Result]) -> None:
        self.result = result
        self._collect_moving()
        self.Refresh()

    def show_surface(self, surface: Surface) -> None:
        if surface != self.surface:
            self.surface = surface
            self._collect_still()
            self._collect_moving()
            self.Refresh()

    def show_before(self, before: bool) -> None:
        self.before = before
        self._collect_moving()
        self.Refresh()

    def choose(self, i: Optional[int]) -> None:
        """Highlights a text and brings it into view."""
        self.chosen = i
        if i is not None and self.board is not None:
            t = self.board.texts[i]
            p = self.result.placements.get(i) if self.result else None
            self.show_surface(p.surface if p else t.surface)
            x, y = p.center if p else t.box()[:2]
            sx, sy = self._to_screen(x, y)
            w, h = self.GetClientSize()
            if not (0.1 * w < sx < 0.9 * w and 0.1 * h < sy < 0.9 * h) or self.scale < 12:
                self.scale = max(self.scale, 12.0)
                m = self._mirror()
                self.origin = (w / 2 - m * x * self.scale, h / 2 - y * self.scale)
                self.fitted = False
        self._collect_moving()
        self.Refresh()

    def _collect_still(self) -> None:
        self.still, self.paths = [], {}
        b, s = self.board, self.surface
        if b is None:
            return
        self._add(self.still, BODY, [Shape(c.body, filled=True) for c in b.components if c.side == s.side and c.body is not None])
        self._add(self.still, VIA, b.tented_vias[s.side])
        if s.kind == "silk":
            self._add(self.still, PAD, [shape for shape, _ in b.openings[s.side]])
        self._add(self.still, GRAPHICS, b.graphics.get(s, []))
        self._add(self.still, EDGE, [Shape(e.pts, max(e.radius, 0.05), e.filled, e.holes) for e in b.edges])

    def _collect_moving(self) -> None:
        self.moving = []
        self.paths = {k: v for k, v in self.paths.items() if k[0] == "still"}
        if self.board is None:
            return
        groups = defaultdict(list)
        for i, t in enumerate(self.board.texts):
            p = self.result.placements.get(i) if self.result else None
            if p is None or self.before:
                if t.surface == self.surface:
                    groups[MOVED if p is not None else FIXED] += [g.placed(t.angle, *t.pos) for g in t.glyphs]
            elif p.surface == self.surface:
                groups[CHOSEN if i == self.chosen else colour(p)] += final_glyphs(t, p)
        for c, shapes in groups.items():
            self._add(self.moving, c, shapes)

    @staticmethod
    def _add(where: list, c, shapes: List[Shape]) -> None:
        by_width = defaultdict(list)
        for s in shapes:
            if s.filled:
                by_width[None].append(s)
            if s.radius > 0 or not s.filled:
                by_width[max(2 * s.radius, 0.02)].append(s)
        where += [(c, width, items) for width, items in by_width.items()]

    # ---- drawing -------------------------------------------------------

    def _mirror(self) -> int:
        return -1 if self.surface.side == "B" else 1  # the back as seen from the back

    def _to_screen(self, x, y):
        return self._mirror() * x * self.scale + self.origin[0], y * self.scale + self.origin[1]

    def fit(self) -> None:
        if self.board is None:
            return
        b = self.board
        area = Rect.around([e.bbox() for e in b.edges]) or Rect.around([c.core for c in b.components]) or Rect(0, 0, 10, 10)
        area = area.grown(1 + 0.02 * max(area.w, area.h))
        w, h = self.GetClientSize()
        self.scale = max(0.1, min(w / area.w, h / area.h))
        self.origin = (w / 2 - self._mirror() * area.cx * self.scale, h / 2 - area.cy * self.scale)
        self.fitted = True
        self.Refresh()

    def _path(self, gc, key, width, shapes):
        """Paths are kept in board units and scaled by the transform."""
        if key in self.paths:
            return self.paths[key]
        path = gc.CreatePath()
        for s in shapes:
            for ring in (s.pts, *s.holes):
                if len(ring) == 1:
                    ring = np.vstack((ring, ring + (0.001, 0)))
                pts = ring.tolist()
                path.MoveToPoint(*pts[0])
                for x, y in pts[1:]:
                    path.AddLineToPoint(x, y)
                if s.filled:
                    path.CloseSubpath()
        self.paths[key] = path
        return path

    def _paint(self, _event) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        dc.SetBackground(wx.Brush(wx.Colour(*BACKGROUND)))
        dc.Clear()
        if self.board is None:
            return
        gc = wx.GraphicsContext.Create(dc)
        gc.SetAntialiasMode(wx.ANTIALIAS_DEFAULT)
        gc.Translate(*self.origin)
        gc.Scale(self._mirror() * self.scale, self.scale)
        for name, items in (("still", self.still), ("moving", self.moving)):
            for n, (c, width, shapes) in enumerate(items):
                path = self._path(gc, (name, n), width, shapes)
                if width is None:
                    gc.SetBrush(gc.CreateBrush(wx.Brush(wx.Colour(*c))))
                    gc.FillPath(path, wx.ODDEVEN_RULE)
                else:
                    pen = wx.GraphicsPenInfo(wx.Colour(*c)).Width(max(width, 0.8 / self.scale)).Cap(wx.CAP_ROUND).Join(wx.JOIN_ROUND)
                    gc.SetPen(gc.CreatePen(pen))
                    gc.StrokePath(path)

    # ---- mouse ---------------------------------------------------------

    def _size(self, event) -> None:
        if self.fitted:
            self.fit()
        self.Refresh()
        event.Skip()

    def _wheel(self, event) -> None:
        f = 1.25 if event.GetWheelRotation() > 0 else 0.8
        if not 0.2 < self.scale * f < 2000:
            return
        x, y = event.GetPosition()
        self.origin = (x - (x - self.origin[0]) * f, y - (y - self.origin[1]) * f)
        self.scale *= f
        self.fitted = False
        self.Refresh()

    def _down(self, event) -> None:
        self.drag = (event.GetPosition(), self.origin, False)
        self.CaptureMouse()
        self.SetFocus()

    def _motion(self, event) -> None:
        if self.drag is None or not event.Dragging():
            return
        start, origin, _ = self.drag
        d = event.GetPosition() - start
        if abs(d.x) + abs(d.y) > 3 or self.drag[2]:
            self.drag = (start, origin, True)
            self.origin = (origin[0] + d.x, origin[1] + d.y)
            self.fitted = False
            self.Refresh()

    def _up(self, event) -> None:
        drag, self.drag = self.drag, None
        if self.HasCapture():
            self.ReleaseMouse()
        if drag is None or drag[2] or self.board is None or self.result is None:
            return
        x, y = event.GetPosition()
        bx, by = (x - self.origin[0]) / self.scale * self._mirror(), (y - self.origin[1]) / self.scale
        for i, p in self.result.placements.items():
            if p.surface == self.surface and p.rect.grown(0.2).contains(bx, by):
                self.on_pick(i)
                return
