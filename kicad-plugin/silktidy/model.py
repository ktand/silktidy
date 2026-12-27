"""What the placer knows about a board, and what the user may choose."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from .geometry import Rect, Shape, bounds, frame_of, from_frame


class Surface(NamedTuple):
    side: str  # "F" or "B"
    kind: str  # "silk" or "fab"


@dataclass
class Component:
    ref: str
    lib: str
    side: str
    angle: float
    pos: Tuple[float, float]
    core: Rect  # around pads, silkscreen graphics and body, in the component's frame turned about pos
    body: Optional[np.ndarray] = None  # outline that hides texts under it once the part is mounted
    locked: bool = False

    @property
    def frame(self) -> float:
        return frame_of(self.angle)

    @property
    def core_box(self) -> np.ndarray:
        (x, y), = from_frame([(self.core.cx, self.core.cy)], self.frame, self.pos)
        return np.array((x, y, self.core.w, self.core.h, self.frame))


@dataclass
class TextItem:
    key: str
    kind: str  # "reference", "value", "field", "footprint text" or "board text"
    label: str  # what is printed
    surface: Surface
    pos: Tuple[float, float]
    angle: float
    size: Tuple[float, float]  # width, height
    stroke: float
    # as drawn at the origin with angle 0; for lines radius is half the stroke
    glyphs: List[Shape] = field(default_factory=list)
    comp: Optional[int] = None
    locked: bool = False
    selected: bool = True
    margin: float = 0.0  # box around the letters (knockout texts)

    @property
    def name(self) -> str:
        return self.label if self.kind == "reference" else f"{self.label!r} ({self.kind})"

    def local_box(self) -> Rect:
        """Around the centre lines of the letters, at the text's own size."""
        boxes = [Shape(g.pts).bbox() for g in self.glyphs]
        return Rect.around(boxes) or Rect(0, 0, 0, 0)

    def box(self) -> np.ndarray:
        """Around the letters where the text is now: cx, cy, width, height, frame."""
        r = Rect.around([g.bbox() for g in self.glyphs]) or Rect(0, 0, 0, 0)
        (x, y), = Shape([(r.cx, r.cy)]).placed(self.angle, *self.pos).pts
        w, h = r.w + 2 * self.margin, r.h + 2 * self.margin
        frame = frame_of(self.angle)
        if round((self.angle - frame) / 90) % 2:
            w, h = h, w
        return np.array((x, y, w, h, frame))

    def rect(self) -> Rect:
        return Rect(*bounds(self.box()[None, :])[0])


@dataclass
class Board:
    """Shapes are lists of (shape, extra distance to keep)."""

    components: List[Component] = field(default_factory=list)
    texts: List[TextItem] = field(default_factory=list)
    edges: List[Shape] = field(default_factory=list)
    # per side: where the solder mask is open, or drilled away
    openings: Dict[str, List[Tuple[Shape, float]]] = field(default_factory=lambda: {"F": [], "B": []})
    tented_vias: Dict[str, List[Shape]] = field(default_factory=lambda: {"F": [], "B": []})
    graphics: Dict[Surface, List[Shape]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


SIDES = {"both": ("F", "B"), "front": ("F",), "back": ("B",)}


@dataclass
class Options:
    side: str = "both"  # both, front, back
    selected_only: bool = False
    # which texts to place
    references: bool = True
    values: bool = False
    value_layer: str = "fab"  # fab, silk, keep
    other_fields: bool = False
    footprint_texts: bool = False
    board_texts: bool = False
    locked_footprints: bool = False
    keep_good: bool = False
    # size
    set_size: bool = False
    text_height: float = 1.0
    text_width: float = 1.0
    text_stroke: float = 0.15
    allow_shrink: bool = True
    min_percent: float = 70.0
    min_height: float = 0.8
    min_stroke: float = 0.08
    uniform: str = "off"  # off, type, board
    # position
    rotation: str = "both"  # horizontal, both, along
    preferred: str = "above"  # above, below, left, right, any
    max_distance: float = 3.0
    clearance: float = 0.15  # to solder mask openings and holes
    text_gap: float = 0.1  # to other silkscreen
    edge_clearance: float = 0.3
    avoid_vias: bool = False
    allow_under_body: bool = False
    no_room: str = "leave"  # leave, hide

    CHOICES = {
        "side": tuple(SIDES),
        "value_layer": ("fab", "silk", "keep"),
        "uniform": ("off", "type", "board"),
        "rotation": ("horizontal", "both", "along"),
        "preferred": ("above", "below", "left", "right", "any"),
        "no_room": ("leave", "hide"),
    }
    RANGES = {
        "text_height": (0.1, 50.0),
        "text_width": (0.1, 50.0),
        "text_stroke": (0.01, 10.0),
        "min_percent": (10.0, 100.0),
        "min_height": (0.1, 50.0),
        "min_stroke": (0.0, 10.0),
        "max_distance": (0.1, 50.0),
        "clearance": (0.0, 5.0),
        "text_gap": (0.0, 5.0),
        "edge_clearance": (0.0, 10.0),
    }

    def to_dict(self) -> dict:
        return asdict(self)

    def updated(self, values: dict) -> "Options":
        """With the given values; unknown names are ignored, bad values raise ValueError."""
        out = {**self.to_dict()}
        for f in fields(self):
            if f.name not in values:
                continue
            v = values[f.name]
            if f.name in self.CHOICES:
                if v not in self.CHOICES[f.name]:
                    raise ValueError(f"{f.name}: {v!r} is not one of {', '.join(self.CHOICES[f.name])}")
            elif f.name in self.RANGES:
                lo, hi = self.RANGES[f.name]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                    raise ValueError(f"{f.name}: {v!r} is not a number from {lo:g} to {hi:g}")
                v = float(v)
            elif not isinstance(v, bool):
                raise ValueError(f"{f.name}: {v!r} is not true or false")
            out[f.name] = v
        return Options(**out)


@dataclass
class Placement:
    """Where one text goes."""

    status: str  # placed, kept, unplaced, hidden
    box: np.ndarray  # around the letters: cx, cy, width, height, frame
    angle: float = 0.0
    size: Tuple[float, float] = (1.0, 1.0)
    stroke: float = 0.15
    surface: Optional[Surface] = None
    shrunk: float = 1.0  # height relative to the wanted height
    under_body: bool = False
    reason: str = ""

    @property
    def center(self) -> Tuple[float, float]:
        return float(self.box[0]), float(self.box[1])

    @property
    def rect(self) -> Rect:
        return Rect(*bounds(self.box[None, :])[0])


@dataclass
class Result:
    placements: Dict[int, Placement]  # by index in Board.texts
    skipped: Dict[int, str]  # texts left alone, and why
    before: int = 0  # texts that touched something before
    after: int = 0
    cancelled: bool = False
    warnings: List[str] = field(default_factory=list)

    def count(self, *status: str) -> int:
        return sum(p.status in status for p in self.placements.values())
