"""Tests of the settings file, the report and the plugin's own files; no KiCad needed:

    python -m unittest discover -s kicad-plugin/tests
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np

PLUGIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PLUGIN)

from silktidy import report, settings  # noqa: E402
from silktidy.model import Board, Options, Placement, Result, Surface, TextItem  # noqa: E402


class Settings(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def write(self, text):
        with open(os.path.join(self.folder, settings.FILE), "w", encoding="utf-8") as f:
            f.write(text)

    def test_come_back_as_saved(self):
        o = Options().updated({"values": True, "min_percent": 55, "rotation": "along", "no_room": "hide"})
        settings.save(self.folder, o)
        self.assertEqual(settings.load(self.folder, Options()), o)

    def test_selection_is_not_kept(self):
        settings.save(self.folder, Options(selected_only=True))
        self.assertFalse(settings.load(self.folder, Options()).selected_only)
        self.assertTrue(settings.load(self.folder, Options(selected_only=True)).selected_only)

    def test_no_file_or_no_project_gives_the_defaults(self):
        o = Options(clearance=0.2)
        self.assertEqual(settings.load(self.folder, o), o)
        self.assertEqual(settings.load("", o), o)

    def test_missing_and_unknown_names(self):
        self.write('{"clearance": 0.4, "from_a_later_version": 1}')
        self.assertEqual(settings.load(self.folder, Options(text_gap=0.3)), Options(clearance=0.4, text_gap=0.3))

    def test_bad_files_are_refused_by_name(self):
        for text in ("{", "[]", '{"min_percent": "a lot"}', '{"min_percent": 900}', '{"clearance": NaN}', '{"values": 1}', '{"side": "top"}'):
            self.write(text)
            with self.assertRaisesRegex(ValueError, settings.FILE, msg=text):
                settings.load(self.folder, Options())


class Report(unittest.TestCase):
    def setUp(self):
        def text(name):
            return TextItem(name, "reference", name, Surface("F", "silk"), (0, 0), 0.0, (1, 1), 0.15, [], None)

        def put(status, **more):
            return Placement(status, np.zeros(5), **more)

        self.board = Board(texts=[text(n) for n in ("R10", "R2", "C1", "C2", "C3", "U1")])
        self.result = Result({0: put("placed"), 1: put("placed"), 2: put("unplaced", reason="no room"),
                              3: put("placed", size=(0.8, 0.8), shrunk=0.8), 4: put("kept")}, {5: "locked"}, 3, 1)

    def test_what_needs_a_look_comes_first(self):
        rows = report.rows(self.board, self.result)
        self.assertEqual([r[1] for r in rows], ["C1", "C2", "U1", "C3", "R2", "R10"])
        self.assertEqual([r[3] for r in rows], [True] + [False] * 5)
        self.assertIn("0.80 mm", rows[1][2])
        self.assertIn("80%", rows[1][2])

    def test_summary(self):
        self.assertEqual(report.summary(self.result), "3 placed (1 smaller), 1 already good, 1 without room, 1 not changed (locked). "
                                                      "Texts that touch something: 3 before, 1 after.")

    def test_nothing_to_place(self):
        self.assertIn("Choose what to place", report.summary(Result({}, {})))
        self.assertIn("1 not changed (locked)", report.summary(Result({}, {5: "locked"})))
        self.assertIn("selected in KiCad", report.summary(Result({}, {}), selected_only=True))


class PluginFiles(unittest.TestCase):
    def test_all_files_of_plugin_json_are_there(self):
        with open(os.path.join(PLUGIN, "plugin.json"), encoding="utf-8") as f:
            plugin = json.load(f)
        for action in plugin["actions"]:
            for name in (action["entrypoint"], *action["icons-light"], *action["icons-dark"]):
                self.assertTrue(os.path.isfile(os.path.join(PLUGIN, name)), name)


if __name__ == "__main__":
    unittest.main()
