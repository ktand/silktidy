# Silktidy

**Automatic placement of reference designators for KiCad 10.**

Silktidy puts every designator next to its own part, clear of pads, holes, other
silkscreen and the board edge. It can shrink text where space is tight, within
limits you set, and it can place component values and other texts too. Locked
texts are never touched.

| Before | After |
|---|---|
| ![Designators on the board as it comes, many of them sideways](docs/before.png) | ![The same area after one run, most of them level and none in conflict](docs/after.png) |

*Part of KiCad's demo board `kit-dev-coldfire-xilinx_5213`, before and after one
run with the default options.*

## Features

- **Live preview.** See the result before anything is written, and watch it
  change with the options.
- **One undo** in KiCad takes everything back.
- **Locked means locked.** Locked texts are never moved or changed. Texts on
  locked footprints are left alone too, unless you say otherwise.
- **Shrinks only when it has to**, down to a percentage and a height you choose.
  Like footprints can be kept at the same size.
- **Sets a new text size** for the whole board, if you want one, before placing.
- **Component values** as well, on the fabrication layer or the silkscreen.
- **Works on a selection**, on one side or on the whole board.
- **Follows turned parts**, such as those at 45°.
- **Tells you what did not fit**, with a click to find it on the board.
- **Settings per project**, in a small file you can share with others.

## Installing

You need KiCad 10. Any Python 3.9 or later can run the installer, KiCad's own
included (`C:\Program Files\KiCad\10.0\bin\python.exe`).

```sh
git clone https://github.com/ktand/silktidy.git
cd silktidy
python tools/install.py
```

Then:

1. In KiCad, turn on **Preferences → Plugins → Enable KiCad API**.
2. Close KiCad completely, the project window too, and start it again.
3. Open a board. KiCad now sets up a Python environment for the plugin, which
   needs the internet and takes up to a minute the first time. After that
   **Place Silkscreen Texts**, an "R1" with a part under it, is at the right end
   of the toolbar.

To install by hand, copy the `kicad-plugin` folder to
`Documents/KiCad/10.0/plugins/silktidy` (on Linux
`~/.local/share/kicad/10.0/plugins/silktidy`).

### The button does not show up

Close KiCad completely and start it once more. Reopening only the PCB editor is
not enough. With more than one plugin installed, KiCad 10 can start fetching the
packages before the new environment is ready. That attempt fails without a word,
and the next start completes it.

If that does not help, check that the API is turned on, then delete the folder
`io.github.ktand.silktidy` in KiCad's `python-environments` folder (on Windows
`%LOCALAPPDATA%\KiCad\10.0\python-environments`) and start KiCad again.

## Using it

![The window: options on the left, the board as it will look on the right](docs/window.png)

1. Select footprints first if you only want to place their texts. With nothing
   selected, the whole board is done.
2. Press the button. The preview follows as you change the options.
3. Look through the list. Texts that need a look are at the top; click one to see
   it in the preview. **Select in KiCad** selects their footprints on the board.
4. Press **Apply to board**.

If the board was changed in KiCad meanwhile, the plugin says so and offers to
read it again, instead of writing old places over new work.

### Options

| Option | Default | |
|---|---|---|
| Side | Both | Front, back or both |
| Only what is selected in KiCad | Off | On by itself when something is selected |
| Reference designators | On | |
| Component values | Off | On the fabrication layer (default), the silkscreen, or the layer they are on |
| Other visible fields, footprint texts, board texts | Off | Free board texts are moved as little as possible |
| Leave texts that are already fine | Off | Only touches the ones with a problem |
| Also on locked footprints | Off | For unlocked texts of footprints that are locked |
| Set all to the same size | Off | Height, width and line thickness, before placing |
| Make smaller where there is no room | On, to 70 % | Never lower than the given height, which starts at the board's own minimum if it has one |
| Keep the same size | No | If one text has to be smaller, the others follow: among like footprints, or on the whole board |
| Preferred side | Above | Above, below, left, right or whichever is nearest |
| Direction | Horizontal, vertical if needed | Or always horizontal, or along the component |
| Farthest from component | 3 mm | |
| Distance to pads, silkscreen, board edge | 0.15, 0.1, 0.3 mm | The first two are raised to the board's silkscreen clearance if that is larger |
| Never on covered vias | Off | Otherwise they are avoided when possible. Open vias are always avoided |
| Under the component as a last resort | Off | Readable until the component is mounted |
| If there is no room | Leave it | Or hide it |

**Remember these settings** keeps them in `silktidy.json` beside the board.

## Results on KiCad's demo boards

One run with the default options. A conflict is a designator that touches
something, or is closer to it than the distances above.

| Board | Designators | Conflicts before | Conflicts after | Made smaller |
|---|---|---|---|---|
| interf_u | 22 | 1 | 0 | 0 |
| StickHub | 32 | 8 | 1 | 0 |
| pic_programmer | 63 | 13 | 0 | 0 |
| complex_hierarchy | 68 | 5 | 0 | 0 |
| tinytapeout-demo | 107 | 48 | 0 | 0 |
| multichannel_mixer | 114 | 5 | 0 | 0 |
| kit-dev-coldfire-xilinx_5213 | 160 | 23 | 0 | 2 |
| video | 183 | 33 | 0 | 1 |

StickHub is packed tight: one capacitor has no room for its designator within the
default limits, and the plugin says so.

## Good to know

- A text is made smaller only after every place at full size has been tried, also
  by moving its neighbours, or when that is what it takes to show which part it
  belongs to.
- Size is counted from what the text has when the plugin reads the board. Texts
  that were made smaller in an earlier run therefore stay small. Use **Set all to
  the same size** to start over from full size.
- A hidden text is not placed in later runs until it is made visible in KiCad.
- Texts lower than 0.2 mm are left alone; they are not meant to be read.
- Custom design rules (`.kicad_dru`) are not read. Run DRC afterwards as usual.

## Compatibility

Tested with KiCad 10.0.8 on Windows. macOS and Linux should work but have not
been tried.

Silktidy uses KiCad's IPC API through
[kicad-python](https://pypi.org/project/kicad-python/), not the old `pcbnew`
module that is on its way out. It has not been tried with KiCad 11. The Python
that KiCad runs plugins with must have wxPython; KiCad 10 for Windows brings its
own.

## Development

```text
kicad-plugin/
  plugin.json            what KiCad reads
  place_silkscreen.py    the toolbar action
  silktidy/
    placer.py, geometry.py, model.py           the placement; numpy only, no KiCad
    kicad_io.py, kicad_call.py                 reads and writes the board
    ui.py, preview.py, report.py, settings.py  the window
  tests/                 unit tests; no KiCad needed
  tools/make_icons.py    draws the toolbar icons
tools/install.py         installs the plugin
```

```sh
python -m unittest discover -s kicad-plugin/tests   # needs numpy
python tools/install.py --link                      # symlink instead of copy
```

Bug reports and ideas are welcome in the
[issues](https://github.com/ktand/silktidy/issues). For a board where the result
is poor, a picture of the area and the options you used say the most.

## License

[MIT](LICENSE)
