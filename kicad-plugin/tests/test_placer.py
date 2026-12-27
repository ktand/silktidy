"""Tests of the placement engine; no KiCad needed:

    python -m unittest discover -s kicad-plugin/tests
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from silktidy.geometry import (  # noqa: E402
    Grid, Rect, Shape, Window, arc_points, bounds, distances, frame_of, from_frame, hull, overlaps, to_frame,
)
from silktidy.model import Board, Component, Options, Surface, TextItem  # noqa: E402
from silktidy.placer import place  # noqa: E402

FRONT, FAB = Surface("F", "silk"), Surface("F", "fab")


def rect_shape(cx, cy, w, h, angle=0.0):
    return Shape([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], filled=True).placed(angle, cx, cy)


class Builder:
    """Boards of chip components with a pad at each end."""

    def __init__(self, w=40.0, h=30.0):
        ring = np.array([(0, 0), (w, 0), (w, h), (0, h), (0, 0)], float)
        self.board = Board(edges=[Shape(ring[i : i + 2], 0.05) for i in range(4)])

    def part(self, x, y, angle=0.0, w=1.6, h=0.8, lib="R_0603", locked=False, body=True):
        n = len(self.board.components)
        for end in (-1, 1):
            (px, py), = Shape([(end * w / 2, 0)]).placed(angle, x, y).pts
            self.board.openings["F"].append((rect_shape(px, py, 0.8, h, angle), 0.0))
        outline = rect_shape(x, y, w, h, angle).pts
        frame = frame_of(angle)
        pts = np.vstack([s.pts for s, _ in self.board.openings["F"][-2:]] + [outline])
        core = Shape(to_frame(pts, frame, (x, y))).bbox()
        self.board.components.append(Component(f"R{n + 1}", lib, "F", angle, (x, y), core, outline if body else None, locked))
        self.text(x, y, comp=n, label=f"R{n + 1}")
        return n

    def text(self, x, y, comp=None, label="R1", kind="reference", surface=FRONT, size=1.0, angle=0.0, **more):
        w, h, stroke = 0.9 * size * len(label), size, 0.15 * size
        glyph = Shape([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2), (-w / 2, -h / 2)], stroke / 2)
        self.board.texts.append(TextItem(f"t{len(self.board.texts)}", kind, label, surface, (x, y), angle, (size, size), stroke,
                                         [glyph], comp, **more))
        return len(self.board.texts) - 1


class Geometry(unittest.TestCase):
    def test_arc(self):
        pts = arc_points((1, 0), (0, 1), (-1, 0))
        self.assertTrue(np.allclose(np.hypot(*pts.T), 1, atol=1e-9))
        self.assertGreater(pts[:, 1].min(), -1e-9)

    def test_hull(self):
        self.assertEqual(len(hull(np.array([(0, 0), (2, 0), (1, 1), (2, 2), (0, 2), (1, 0)], float))), 4)

    def test_grid_marks_all_a_shape_touches(self):
        g = Grid(Rect(0, 0, 10, 10), 0.1)
        rng = np.random.default_rng(1)
        for _ in range(20):
            mask = g.empty()
            s = rect_shape(*rng.uniform(3, 7, 2), *rng.uniform(0.3, 4, 2), rng.uniform(0, 90))
            g.stamp(mask, s, 0.2)
            t = rng.uniform(-0.5, 0.5, (400, 2))
            (a, b, _, d) = s.pts
            inside = a + (t[:, :1] + 0.5) * (b - a) + (t[:, 1:] + 0.5) * (d - a)
            i, j = (inside / 0.1).astype(int).T
            self.assertTrue(mask[j, i].all())
            area = mask.sum() * 0.01
            self.assertLess(area, sum_area(s, 0.2 + 0.15))

    def test_fill_with_hole(self):
        g = Grid(Rect(0, 0, 10, 10), 0.1)
        mask = g.empty()
        g.stamp(mask, Shape([(1, 1), (9, 1), (9, 9), (1, 9)], filled=True, holes=[np.array([(3, 3), (7, 3), (7, 7), (3, 7)])]))
        self.assertTrue(mask[20, 20])
        self.assertFalse(mask[50, 50])
        self.assertFalse(mask[5, 5])

    def test_overlap_of_turned_boxes(self):
        a = np.array([(0, 0, 2, 2, 45.0)])
        self.assertFalse(overlaps(a, np.array([(1.6, 1.6, 1, 1, 0.0)]), 0)[0, 0])  # only their bounds overlap
        self.assertTrue(overlaps(a, np.array([(1.6, 0, 1, 1, 0.0)]), 0)[0, 0])

    def test_distance(self):
        a = np.array([(0, 0, 2, 2, 0.0)])
        self.assertAlmostEqual(distances(a, np.array([(4, 5, 2, 2, 0.0)]))[0, 0], np.hypot(2, 3))
        self.assertAlmostEqual(distances(a, np.array([(4, 0, 2, 2, 45.0)]))[0, 0], 3 - 2**0.5, places=6)

    def test_turned_window_agrees_with_the_shapes(self):
        g = Grid(Rect(0, 0, 20, 20), 0.05)
        mask = g.empty()
        blocker = np.array((11.0, 9.0, 2.0, 1.0, 0.0))
        g.stamp(mask, rect_shape(*blocker[:4]))
        window = Window(g, Rect(6, 6, 14, 14), 30.0, (10, 10))
        total = window.totals(window.view(window.cut(mask)))
        rng = np.random.default_rng(2)
        middle = rng.uniform(8, 12, (500, 2))
        rect = np.column_stack((middle - (0.8, 0.3), middle + (0.8, 0.3)))
        found = window.sums(total, window.corners(*rect.T)) > 0
        boxes = np.column_stack((from_frame(middle, 30.0, (10, 10)), np.full((500, 3), (1.6, 0.6, 30.0))))
        self.assertTrue(found[overlaps(boxes, blocker[None, :], 0)[:, 0]].all())  # never misses
        self.assertFalse(found[~overlaps(boxes, blocker[None, :], 0.25)[:, 0]].any())  # nor exaggerates


def sum_area(s, d):
    a, b, _, e = s.pts
    return (np.hypot(*(b - a)) + 2 * d) * (np.hypot(*(e - a)) + 2 * d)


class Placing(unittest.TestCase):
    def check(self, board, result, options):
        """Independently of the grid: nothing overlaps."""
        shown = [(i, p) for i, p in result.placements.items() if p.status in ("placed", "kept")]
        for surface in {p.surface for _, p in shown}:
            boxes = np.array([p.box for _, p in shown if p.surface == surface])
            hit = overlaps(boxes, boxes, options.text_gap - 0.01)
            np.fill_diagonal(hit, False)
            self.assertFalse(hit.any(), "texts overlap")
            if surface.kind != "silk":
                continue
            g = Grid(Rect(-5, -5, 60, 60), 0.02)
            mask = g.empty()
            for s, extra in board.openings[surface.side]:
                g.stamp(mask, s, extra + options.clearance - 0.05)
            for b in boxes:
                w = Window(g, Rect(b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2), b[4], (b[0], b[1]))
                self.assertFalse(w.view(w.cut(mask)).any(), "a text is on a pad")
            edges = bounds(boxes)
            size = Rect.around([e.bbox() for e in board.edges])
            self.assertGreaterEqual(edges[:, 0].min(), size.x0 + options.edge_clearance)
            self.assertLessEqual(edges[:, 3].max(), size.y1 - options.edge_clearance)

    def run_it(self, b, **options):
        o = Options().updated(options)
        r = place(b.board, o)
        self.check(b.board, r, o)
        return r

    def test_single_goes_above_and_centred(self):
        b = Builder()
        b.part(20, 15)
        p = self.run_it(b).placements[0]
        self.assertEqual((p.status, p.angle, p.shrunk), ("placed", 0.0, 1.0))
        self.assertAlmostEqual(p.center[0], 20, places=3)
        self.assertLess(p.center[1], 14.2)
        self.assertGreater(p.center[1], 13.2)

    def test_preferred_side(self):
        for side, axis, sign in (("below", 1, 1), ("left", 0, -1), ("right", 0, 1)):
            b = Builder()
            b.part(20, 15)
            x = self.run_it(b, preferred=side).placements[0].center
            self.assertGreater(sign * (x[axis] - (20, 15)[axis]), 0.8, side)

    def test_locked_text_is_left_alone_and_avoided(self):
        b = Builder()
        b.part(20, 15)
        b.part(20, 17.6)
        b.board.texts[0].locked = True
        b.board.texts[0].pos = (20, 16.3)  # where R2's would go
        r = self.run_it(b)
        self.assertNotIn(0, r.placements)
        self.assertEqual(r.skipped[0], "locked")
        self.assertFalse(overlaps(r.placements[1].box[None, :], b.board.texts[0].box()[None, :], 0.1)[0, 0])

    def test_text_of_locked_footprint(self):
        b = Builder()
        b.part(20, 15, locked=True)
        self.assertEqual(self.run_it(b).skipped, {0: "its footprint is locked"})
        self.assertEqual(self.run_it(b, locked_footprints=True).count("placed"), 1)

    def crowd(self):
        """A row so tight that full-size texts cannot stay near their parts."""
        b = Builder(12, 4.6)
        for k in range(4):
            b.part(1.6 + 2.8 * k, 1.1)
            b.part(1.6 + 2.8 * k, 3.4)
        return b

    def test_shrinks_only_when_allowed(self):
        big = {"set_size": True, "text_width": 1.5, "text_height": 1.5, "text_stroke": 0.2, "max_distance": 1.0}
        r = self.run_it(self.crowd(), allow_shrink=False, **big)
        self.assertGreater(r.count("unplaced"), 0)
        self.assertTrue(all(p.shrunk == 1 for p in r.placements.values()))
        s = self.run_it(self.crowd(), min_percent=40, min_height=0.6, **big)
        self.assertGreater(s.count("placed"), r.count("placed"))
        heights = [p.size[1] for p in s.placements.values() if p.status == "placed"]
        self.assertGreaterEqual(min(heights), 0.6 - 1e-9)
        self.assertLess(min(heights), 1.5)

    def test_min_height_beats_min_percent(self):
        r = self.run_it(self.crowd(), set_size=True, text_width=1.5, text_height=1.5, min_percent=10, min_height=1.2, max_distance=1.0)
        self.assertTrue(all(p.size[1] >= 1.2 - 1e-9 for p in r.placements.values() if p.status == "placed"))

    def test_text_below_the_least_height_is_not_enlarged(self):
        b = Builder()
        b.part(20, 15)
        b.board.texts[0].size = (0.5, 0.5)
        self.assertEqual(self.run_it(b, min_height=0.8).placements[0].size, (0.5, 0.5))

    def test_uniform_size(self):
        big = {"set_size": True, "text_width": 1.5, "text_height": 1.5, "text_stroke": 0.2, "max_distance": 1.0, "min_percent": 40, "min_height": 0.5}
        b = self.crowd()
        r = self.run_it(b, uniform="type", **big)
        self.assertEqual(len({round(p.size[1], 6) for p in r.placements.values() if p.status == "placed"}), 1)

    def test_unplaced_is_unchanged_or_hidden(self):
        for how, status in (("leave", "unplaced"), ("hide", "hidden")):
            b = Builder(3, 1.6)
            b.part(1.5, 0.8)
            r = self.run_it(b, no_room=how)
            self.assertEqual(r.placements[0].status, status)
            self.assertIn("no free place", r.placements[0].reason)
            self.assertEqual(r.placements[0].size, (1.0, 1.0))

    def test_only_room_is_too_far_away(self):
        b = Builder()
        b.part(20, 15)
        b.board.openings["F"].append((Shape(np.array([(17, 12), (23, 12), (23, 18), (17, 18)], float), filled=True), 0.0))
        r = self.run_it(b, max_distance=1.4)
        self.assertEqual(r.placements[0].status, "unplaced")

    def test_turned_component_gets_turned_text(self):
        b = Builder()
        for k in range(4):
            b.part(15 + 1.1 * k, 12 + 1.1 * k, angle=45)
        r = self.run_it(b)
        self.assertEqual(r.count("placed"), 4)
        self.assertEqual({abs(p.angle) for p in r.placements.values()}, {45.0})
        b = Builder()
        b.part(15, 12, angle=45)
        self.assertEqual(self.run_it(b, rotation="horizontal").placements[0].angle, 0)

    def test_nearest_component_is_its_own(self):
        b = Builder()
        for y in range(3):
            for x in range(4):
                b.part(10 + 4.5 * x, 8 + 2.6 * y)
        r = self.run_it(b)
        self.assertEqual(r.count("placed"), 12)
        cores = np.array([c.core_box for c in b.board.components])
        for i, p in r.placements.items():
            self.assertEqual(int(distances(p.box[None, :], cores)[0].argmin()), i)

    def test_like_components_look_alike(self):
        b = Builder()
        for x in range(6):
            b.part(8 + 4 * x, 15)
        r = self.run_it(b)
        self.assertEqual(len({round(p.center[1], 3) for p in r.placements.values()}), 1)

    def test_not_under_other_component_but_under_a_module(self):
        b = Builder()
        n = b.part(20, 15, w=14, h=10, lib="U")
        b.part(20, 15)  # sits inside: the big one is a module, its area is free to print on
        r = self.run_it(b)
        self.assertEqual(r.placements[1].status, "placed")
        b.board.components[n + 1].body = None  # a logo: the big one is an ordinary part
        self.assertEqual(self.run_it(b).placements[1].status, "unplaced")

    def test_under_own_body_as_last_resort(self):
        b = Builder(9, 6)
        b.part(4.5, 3, w=7.4, h=4.4)
        self.assertEqual(self.run_it(b).placements[0].status, "unplaced")
        p = self.run_it(b, allow_under_body=True).placements[0]
        self.assertEqual((p.status, p.under_body), ("placed", True))

    def test_values_go_to_fab_and_may_cover_pads(self):
        b = Builder()
        b.part(20, 15)
        v = b.text(20, 18, comp=0, label="10k", kind="value", surface=FRONT)
        self.assertNotIn(v, self.run_it(b).placements)
        p = self.run_it(b, values=True).placements[v]
        self.assertEqual((p.status, p.surface), ("placed", FAB))
        self.assertAlmostEqual(p.center[1], 15, delta=0.2)
        fixed = b.text(20, 15, comp=0, label="R1", kind="footprint text", surface=FAB, size=0.6)
        p = self.run_it(b, values=True).placements[v]
        self.assertFalse(overlaps(p.box[None, :], b.board.texts[fixed].box()[None, :], 0.1)[0, 0])
        p = self.run_it(b, values=True, value_layer="keep").placements[v]
        self.assertEqual(p.surface, FRONT)

    def test_board_text_moves_as_little_as_needed(self):
        b = Builder()
        free = b.text(30, 25, label="v1.0", kind="board text")
        b.part(20, 15)
        on_pad = b.text(20.8, 15.2, label="GND", kind="board text", angle=30.0)
        r = self.run_it(b, board_texts=True)
        self.assertAlmostEqual(r.placements[free].center[0], 30, places=3)
        self.assertEqual((r.placements[on_pad].status, r.placements[on_pad].angle), ("placed", 30.0))
        self.assertLess(np.hypot(r.placements[on_pad].center[0] - 20.8, r.placements[on_pad].center[1] - 15.2), 3.01)

    def test_keep_good(self):
        b = Builder()
        b.part(10, 15)
        b.part(20, 15)
        b.board.texts[0].pos = (10, 18)  # free, if not ideal
        r = self.run_it(b, keep_good=True)
        self.assertEqual([r.placements[i].status for i in (0, 1)], ["kept", "placed"])
        self.assertEqual((r.before, r.after), (1, 0))

    def test_text_hidden_by_its_size_stays_so(self):
        b = Builder()
        b.part(20, 15)
        b.board.texts[0].size = (0.0001, 0.0001)
        r = self.run_it(b, set_size=True)
        self.assertEqual((r.placements, len(r.skipped)), ({}, 1))

    def test_smaller_rather_than_beside_another_component(self):
        b = Builder()
        n = b.part(20, 15)
        b.part(23.6, 15)  # leaves no room between the two
        # only a strip above the part is free, and the area around the other one
        for x, y, w, h in ((20, 11.2, 6, 4), (20, 18, 6, 4.5), (9, 15, 17.5, 10)):
            b.board.openings["F"].append((rect_shape(x, y, w, h), 0.0))
        fits = {"set_size": True, "text_width": 1.3, "text_height": 1.3, "max_distance": 5.0}
        p = self.run_it(b, allow_shrink=False, **fits).placements[n]
        self.assertIn("nearer to another", p.reason)
        p = self.run_it(b, min_percent=50, min_height=0.5, **fits).placements[n]
        self.assertEqual((p.status, p.reason), ("placed", ""))
        self.assertLess(p.shrunk, 1)

    def test_side_and_selection(self):
        b = Builder()
        b.part(10, 15)
        b.part(20, 15)
        b.board.texts[0].selected = False
        self.assertEqual(set(self.run_it(b, selected_only=True).placements), {1})
        self.assertEqual(self.run_it(b, side="back").placements, {})

    def test_vias(self):
        b = Builder()
        b.part(20, 15)
        b.board.tented_vias["F"] += [Shape([(x, y)], 0.3) for x in (19, 20, 21) for y in (13.2, 13.9)]
        for avoid in (False, True):
            r = self.run_it(b, avoid_vias=avoid)
            self.assertGreater(r.placements[0].center[1], 15)  # below is free of vias

    def test_open_or_missing_outline_is_reported(self):
        b = Builder()
        b.part(20, 15)
        b.board.edges.pop()
        r = place(b.board, Options())
        self.assertIn("not closed", r.warnings[0])
        self.assertEqual(r.count("placed"), 1)
        b.board.edges.clear()
        self.assertIn("no outline", place(b.board, Options()).warnings[0])

    def test_small_gap_in_outline_is_closed(self):
        b = Builder()
        b.part(20, 15)
        b.board.edges[1].pts[0] += (0, 0.03)
        self.assertEqual(self.run_it(b).warnings, [])

    def test_cancel(self):
        b = Builder()
        b.part(20, 15)
        r = place(b.board, Options(), cancelled=lambda: True)
        self.assertTrue(r.cancelled)

    def test_same_result_every_time(self):
        a, b = (self.run_it(self.crowd()) for _ in range(2))
        self.assertTrue(all(np.array_equal(a.placements[i].box, b.placements[i].box) for i in a.placements))


class Settings(unittest.TestCase):
    def test_round_trip_and_checks(self):
        o = Options().updated({"max_distance": 5, "side": "front", "unknown": 1})
        self.assertEqual(Options().updated(o.to_dict()), o)
        for bad in ({"side": "top"}, {"max_distance": -1}, {"max_distance": "3"}, {"references": 1}, {"min_percent": float("nan")}):
            with self.assertRaises(ValueError):
                Options().updated(bad)


if __name__ == "__main__":
    unittest.main()
