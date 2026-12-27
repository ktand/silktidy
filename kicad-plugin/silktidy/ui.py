"""The window: options on the left, the board as it will look, and what to check."""

from __future__ import annotations

import threading
import traceback
from typing import Callable, Dict, List, Optional

import wx
import wx.lib.scrolledpanel

from . import kicad_io, report, settings
from .kicad_io import BoardChanged, Session
from .model import Options, Result, Surface
from .placer import place
from .preview import Preview

TITLE = "Silktidy"
DELAY_MS = 500  # after the last change of an option, before calculating
VIEWS = {
    "Front silkscreen": Surface("F", "silk"),
    "Back silkscreen": Surface("B", "silk"),
    "Front fabrication": Surface("F", "fab"),
    "Back fabrication": Surface("B", "fab"),
}
LABELS = {
    "side": {"both": "Both sides", "front": "Front", "back": "Back"},
    "value_layer": {"fab": "Fabrication layer", "silk": "Silkscreen", "keep": "The layer they are on"},
    "uniform": {"off": "No", "type": "Among like footprints", "board": "On the whole board"},
    "rotation": {"both": "Horizontal, vertical if needed", "along": "Along the component", "horizontal": "Always horizontal"},
    "preferred": {"above": "Above", "below": "Below", "left": "Left", "right": "Right", "any": "Whichever is nearest"},
    "no_room": {"leave": "Leave it where it was", "hide": "Hide it"},
}


class OptionsPanel(wx.lib.scrolledpanel.ScrolledPanel):
    def __init__(self, parent, on_change: Callable[[], None]):
        super().__init__(parent, style=wx.VSCROLL)
        self.on_change = on_change
        self.controls: Dict[str, wx.Control] = {}
        self.loading = False
        self.outer = wx.BoxSizer(wx.VERTICAL)

        self._section("What to place")
        self._choice("side", "Side")
        self._check("selected_only", "Only what is selected in KiCad")
        self._check("references", "Reference designators")
        self._check("values", "Component values, on:")
        self._choice("value_layer", "", indent=True)
        self._check("other_fields", "Other visible fields")
        self._check("footprint_texts", "Other footprint texts", "Pin names, polarity marks and the like. They usually belong exactly where they are.")
        self._check("board_texts", "Free board texts", "Moved as little as possible, and only if something is in their way.")
        self._check("keep_good", "Leave texts that are already fine")
        self._check("locked_footprints", "Also on locked footprints", "Locked texts are never touched. This is for unlocked texts of footprints that are locked.")

        self._section("Text size")
        self._check("set_size", "Set all to the same size:")
        self._number("text_height", "Height", "mm", indent=True)
        self._number("text_width", "Width", "mm", indent=True)
        self._number("text_stroke", "Line thickness", "mm", indent=True)
        self._check("allow_shrink", "Make smaller where there is no room:")
        self._number("min_percent", "Down to", "%", indent=True)
        self._number("min_height", "But no lower than", "mm", indent=True)
        self._choice("uniform", "Keep the same size", "If one text has to be smaller, the others follow.")

        self._section("Position")
        self._choice("preferred", "Preferred side")
        self._choice("rotation", "Direction")
        self._number("max_distance", "Farthest from component", "mm")
        self._number("clearance", "Distance to pads", "mm", "To solder mask openings and holes.")
        self._number("text_gap", "Distance to silkscreen", "mm")
        self._number("edge_clearance", "Distance to board edge", "mm")
        self._check("avoid_vias", "Never on covered vias", "Otherwise they are avoided when possible. Open vias are always avoided.")
        self._check("allow_under_body", "Under the component as a last resort", "Readable until the component is mounted.")
        self._choice("no_room", "If there is no room")
        self.SetSizer(self.outer)
        self.SetupScrolling(scroll_x=False)

    def _section(self, text: str) -> None:
        label = wx.StaticText(self, label=text)
        label.SetFont(label.GetFont().Bold())
        self.outer.Add(label, 0, wx.LEFT | wx.TOP, 10)
        self.outer.AddSpacer(4)

    def _check(self, name: str, label: str, tip: str = "") -> None:
        c = wx.CheckBox(self, label=label)
        c.Bind(wx.EVT_CHECKBOX, self._changed)
        self._keep(name, c, tip)
        self.outer.Add(c, 0, wx.LEFT | wx.RIGHT | wx.TOP, 6)

    def _row(self, label: str, control: wx.Control, unit: str = "", indent: bool = False) -> None:
        row = wx.BoxSizer(wx.HORIZONTAL)
        if label:
            row.Add(wx.StaticText(self, label=label), 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        row.Add(control, 0 if label else 1, wx.ALIGN_CENTER_VERTICAL)
        if unit:
            row.Add(wx.StaticText(self, label=unit, size=self.FromDIP(wx.Size(24, -1))), 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 4)
        sizer = wx.BoxSizer(wx.HORIZONTAL)
        sizer.AddSpacer(self.FromDIP(26 if indent else 6))
        sizer.Add(row, 1)
        self.outer.Add(sizer, 0, wx.EXPAND | wx.RIGHT | wx.TOP, 6)

    def _choice(self, name: str, label: str, tip: str = "", indent: bool = False) -> None:
        c = wx.Choice(self, choices=list(LABELS[name].values()))
        c.Bind(wx.EVT_CHOICE, self._changed)
        self._keep(name, c, tip)
        self._row(label, c, indent=indent)

    def _number(self, name: str, label: str, unit: str, tip: str = "", indent: bool = False) -> None:
        c = wx.TextCtrl(self, size=self.FromDIP(wx.Size(58, -1)), style=wx.TE_RIGHT)
        c.Bind(wx.EVT_TEXT, self._changed)
        self._keep(name, c, tip)
        self._row(label, c, unit, indent)

    def _keep(self, name: str, control: wx.Control, tip: str) -> None:
        self.controls[name] = control
        if tip:
            control.SetToolTip(tip)

    def _changed(self, _event) -> None:
        if not self.loading:
            self.enable()
            self.on_change()

    def enable(self) -> None:
        c = self.controls
        for name, others in {"values": ("value_layer",), "set_size": ("text_height", "text_width", "text_stroke"),
                             "allow_shrink": ("min_percent", "min_height")}.items():
            for o in others:
                c[o].Enable(c[name].GetValue())

    def show(self, o: Options) -> None:
        self.loading = True
        for name, c in self.controls.items():
            v = getattr(o, name)
            if isinstance(c, wx.CheckBox):
                c.SetValue(v)
            elif isinstance(c, wx.Choice):
                c.SetSelection(list(LABELS[name]).index(v))
            else:
                c.ChangeValue(f"{v:.4g}")
        self.loading = False
        self.enable()

    def read(self, base: Options) -> Options:
        """Raises ValueError with a text for the user."""
        values = {}
        for name, c in self.controls.items():
            if isinstance(c, wx.CheckBox):
                values[name] = c.GetValue()
            elif isinstance(c, wx.Choice):
                values[name] = list(LABELS[name])[c.GetSelection()]
            else:
                lo, hi = Options.RANGES[name]
                try:
                    v = float(c.GetValue().strip().replace(",", "."))
                except ValueError:
                    v = float("nan")
                bad = not lo <= v <= hi
                c.SetBackgroundColour(wx.Colour(255, 190, 185) if bad else wx.NullColour)
                c.Refresh()
                if bad and c.IsEnabled():
                    raise ValueError(f"Enter a number from {lo:g} to {hi:g} in the marked field.")
                values[name] = getattr(base, name) if bad else v
        return base.updated(values)


class Window(wx.Frame):
    def __init__(self):
        super().__init__(None, title=TITLE)
        self.session: Optional[Session] = None
        self.options = Options()
        self.result: Optional[Result] = None
        self.job = 0  # number of the latest calculation; older ones stop
        self.busy = False  # talking to KiCad
        self.rows: List[int] = []

        root = wx.Panel(self)
        self.panel = OptionsPanel(root, self.on_options)
        self.preview = Preview(root, self.on_pick)
        self.view = wx.Choice(root, choices=list(VIEWS))
        self.view.SetSelection(0)
        self.before = wx.CheckBox(root, label="Show as it is now")
        self.legend = wx.StaticText(root, label="White: placed   Pink: smaller   Orange: check   Red: no room   Grey: not moved")
        self.summary = wx.StaticText(root, label="Reading the board from KiCad...", style=wx.ST_NO_AUTORESIZE)
        self.gauge = wx.Gauge(root, range=100, size=self.FromDIP(wx.Size(-1, 6)))
        self.list = wx.ListCtrl(root, style=wx.LC_REPORT | wx.LC_SINGLE_SEL, size=self.FromDIP(wx.Size(-1, 150)))
        self.list.AppendColumn("Text", width=self.FromDIP(140))
        self.list.AppendColumn("Result", width=self.FromDIP(520))
        self.save = wx.CheckBox(root, label=f"Remember these settings for the project ({settings.FILE})")
        self.select = wx.Button(root, label="Select in KiCad")
        self.select.SetToolTip("Selects the footprints of the texts that need a look")
        self.reload = wx.Button(root, label="Read board again")
        self.apply = wx.Button(root, wx.ID_APPLY, "Apply to board")
        self.close = wx.Button(root, wx.ID_CLOSE, "Close")
        self.apply.SetDefault()

        top = wx.BoxSizer(wx.HORIZONTAL)
        top.Add(self.view, 0, wx.ALIGN_CENTER_VERTICAL)
        top.Add(self.before, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 12)
        top.AddStretchSpacer()
        top.Add(self.legend, 0, wx.ALIGN_CENTER_VERTICAL)
        buttons = wx.BoxSizer(wx.HORIZONTAL)
        buttons.Add(self.save, 1, wx.ALIGN_CENTER_VERTICAL)
        for b in (self.reload, self.select, self.apply, self.close):
            buttons.Add(b, 0, wx.LEFT, 8)
        right = wx.BoxSizer(wx.VERTICAL)
        right.Add(top, 0, wx.EXPAND | wx.BOTTOM, 6)
        right.Add(self.preview, 1, wx.EXPAND)
        right.Add(self.gauge, 0, wx.EXPAND | wx.TOP, 6)
        right.Add(self.summary, 0, wx.EXPAND | wx.TOP | wx.BOTTOM, 6)
        right.Add(self.list, 0, wx.EXPAND)
        right.Add(buttons, 0, wx.EXPAND | wx.TOP, 8)
        outer = wx.BoxSizer(wx.HORIZONTAL)
        self.panel.SetMinSize(self.FromDIP(wx.Size(340, -1)))
        outer.Add(self.panel, 0, wx.EXPAND)
        outer.Add(right, 1, wx.EXPAND | wx.ALL, 8)
        root.SetSizer(outer)
        self.SetSize(self.FromDIP(wx.Size(1240, 860)))
        self.SetMinSize(self.FromDIP(wx.Size(900, 600)))

        self.timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, lambda e: self.calculate(), self.timer)
        self.view.Bind(wx.EVT_CHOICE, lambda e: self.preview.show_surface(list(VIEWS.values())[self.view.GetSelection()]))
        self.before.Bind(wx.EVT_CHECKBOX, lambda e: self.preview.show_before(self.before.GetValue()))
        self.list.Bind(wx.EVT_LIST_ITEM_SELECTED, lambda e: self.show_text(self.rows[e.GetIndex()]))
        self.apply.Bind(wx.EVT_BUTTON, self.on_apply)
        self.select.Bind(wx.EVT_BUTTON, self.on_select)
        self.reload.Bind(wx.EVT_BUTTON, lambda e: self.read_board())
        self.close.Bind(wx.EVT_BUTTON, lambda e: self.Close())
        self.Bind(wx.EVT_CLOSE, self.on_close)
        self.Bind(wx.EVT_CHAR_HOOK, self.on_key)
        self.CentreOnScreen()
        self.read_board(first=True)

    # ---- work in the background ----------------------------------------

    def ask_kicad(self, work: Callable, done: Callable) -> None:
        """Runs ``work(progress)`` in a thread, then ``done(value)`` here. One at a time."""
        self.busy = True
        self.enable()

        def run():
            try:
                value, error = work(self.report_progress), None
            except Exception as e:  # noqa: BLE001 - shown to the user
                value, error = None, e
                traceback.print_exc()
            wx.CallAfter(finish, value, error)

        def finish(value, error):
            if not self:
                return  # closed meanwhile
            self.busy = False
            self.gauge.SetValue(0)
            self.enable()
            if error is not None:
                self.fail(error)
            else:
                done(value)

        threading.Thread(target=run, daemon=True).start()

    def report_progress(self, text: str, part: float) -> None:
        def show():
            if self:
                self.gauge.SetValue(int(100 * part))
                self.summary.SetLabel(text)

        wx.CallAfter(show)

    def fail(self, e: Exception) -> None:
        self.summary.SetLabel(str(e))
        if isinstance(e, BoardChanged):
            if wx.MessageBox(f"{e}\n\nRead the board again now?", TITLE, wx.YES_NO | wx.ICON_WARNING, self) == wx.YES:
                self.read_board()
            return
        hint = "\n\nThe API server must be on: Preferences > Plugins > Enable KiCad API." if self.session is None else ""
        wx.MessageBox(f"{e}{hint}", TITLE, wx.OK | wx.ICON_ERROR, self)

    def enable(self) -> None:
        ready = not self.busy and self.session is not None
        self.reload.Enable(not self.busy)
        self.panel.Enable(ready)
        self.panel.enable()
        self.apply.Enable(ready and self.result is not None and self.result.count("placed", "hidden") > 0)
        self.select.Enable(ready and self.result is not None and any(row[3] for row in self.table))
        self.save.Enable(ready and bool(self.session.project_dir))

    @property
    def table(self):
        return report.rows(self.session.board, self.result) if self.result and self.session else []

    # ---- steps ---------------------------------------------------------

    def read_board(self, first: bool = False) -> None:
        self.job += 1
        self.timer.Stop()
        self.set_result(None)

        def done(session: Session):
            self.session = session
            self.SetTitle(f"{TITLE} - {session.name}")
            if first:
                self.first_options()
            self.preview.show_board(session.board)
            self.enable()
            self.calculate()

        self.ask_kicad(lambda progress: kicad_io.read(self.session or kicad_io.connect(), progress), done)

    def first_options(self) -> None:
        defaults = kicad_io.default_options(self.session.rules)
        try:
            self.options = settings.load(self.session.project_dir, defaults)
        except ValueError as e:
            self.options = defaults
            self.session.board.warnings.append(str(e))
        chosen = sum(t.selected for t in self.session.board.texts)
        self.options.selected_only = chosen > 0  # what is selected is what the user is looking at
        self.panel.show(self.options)

    def on_options(self) -> None:
        self.job += 1  # stops the calculation that is running
        self.set_result(None)
        self.timer.StartOnce(DELAY_MS)

    def calculate(self) -> None:
        if self.session is None or self.busy:
            return
        try:
            self.options = self.panel.read(self.options)
        except ValueError as e:
            self.summary.SetLabel(str(e))
            return
        self.job += 1
        job, board, options = self.job, self.session.board, self.options

        def run():
            try:
                result, error = place(board, options, lambda text, part: job == self.job and self.report_progress(text, part),
                                      lambda: job != self.job), None
            except Exception as e:  # noqa: BLE001 - shown to the user
                result, error = None, e
                traceback.print_exc()
            wx.CallAfter(done, result, error)

        def done(result, error):
            if not self or job != self.job:
                return
            self.gauge.SetValue(0)
            if error is not None:
                self.fail(error)
            else:
                self.set_result(result)

        threading.Thread(target=run, daemon=True).start()

    def set_result(self, result: Optional[Result]) -> None:
        self.result = result
        self.preview.show_result(result)
        self.list.DeleteAllItems()
        self.rows = []
        if result is not None:
            for n, (i, name, what, look) in enumerate(self.table):
                self.list.InsertItem(n, name)
                self.list.SetItem(n, 1, what)
                if look:
                    self.list.SetItemFont(n, self.list.GetFont().Bold())
                self.rows.append(i)
            notes = self.session.board.warnings + result.warnings
            self.summary.SetLabel(" ".join([report.summary(result, self.options.selected_only), *notes]))
        self.enable()

    # ---- what the user does --------------------------------------------

    def show_text(self, i: int) -> None:
        self.preview.choose(i)
        names = list(VIEWS.values())
        self.view.SetSelection(names.index(self.preview.surface))

    def on_pick(self, i: int) -> None:
        if i in self.rows:
            n = self.rows.index(i)
            self.list.Select(n)
            self.list.EnsureVisible(n)

    def on_select(self, _event) -> None:
        look = [i for i, _, _, look in self.table if look]
        self.ask_kicad(lambda progress: kicad_io.select(self.session, look), lambda _: self.summary.SetLabel(f"{len(look)} selected in KiCad."))

    def on_apply(self, _event) -> None:
        result, session = self.result, self.session
        if self.save.GetValue():
            try:
                settings.save(session.project_dir, self.options)
            except OSError as e:
                self.fail(e)
                return

        def work(progress):
            n = kicad_io.apply(session, result, progress)
            return n, kicad_io.read(session, progress)

        def done(value):
            n, self.session = value
            for i, t in enumerate(self.session.board.texts):  # reading again must not lose the selection
                t.selected = t.selected or (i < len(session.board.texts) and session.board.texts[i].selected)
            self.preview.show_board(self.session.board)
            self.set_result(None)
            self.summary.SetLabel(f"{n} texts changed. Undo in KiCad takes them all back in one step.")

        self.ask_kicad(work, done)

    def on_key(self, event) -> None:
        if event.GetKeyCode() == wx.WXK_ESCAPE:
            self.Close()
        else:
            event.Skip()

    def on_close(self, event) -> None:
        if self.busy and self.result is not None and event.CanVeto():
            event.Veto()  # the board is being written
            return
        self.job += 1
        self.Destroy()


def run() -> None:
    app = wx.App(False)
    app.SetAppName(TITLE)
    Window().Show()
    app.MainLoop()
