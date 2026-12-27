"""Installs the plugin into KiCad.

    python tools/install.py               # copy into KiCad 10's plugin folder
    python tools/install.py --link        # symlink it instead (development)
    python tools/install.py --kicad 11.0  # another KiCad version
    python tools/install.py --dest DIR    # install somewhere else

Afterwards turn on Preferences > Plugins > "Enable KiCad API", close KiCad
completely and start it again.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

SOURCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kicad-plugin")
NOT_INSTALLED = shutil.ignore_patterns("__pycache__", "tests", "tools")


def documents() -> str:
    """The folder that KiCad keeps the user's own files in."""
    home = os.environ.get("KICAD_DOCUMENTS_HOME")
    if home:
        return os.path.join(home, "KiCad" if sys.platform == "win32" else "kicad")
    if sys.platform == "win32":
        import ctypes  # Documents may be moved, to OneDrive for one

        path = ctypes.create_unicode_buffer(260)
        ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, path)
        return os.path.join(path.value or os.path.expanduser(r"~\Documents"), "KiCad")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Documents/KiCad")
    return os.path.expanduser("~/.local/share/kicad")


def identifier(folder: str) -> str:
    try:
        with open(os.path.join(folder, "plugin.json"), encoding="utf-8") as f:
            return json.load(f).get("identifier", "")
    except (OSError, ValueError, AttributeError):
        return ""


def remove_old_files(dest: str) -> None:
    """Files of an earlier version that this one does not have."""
    for folder, _, names in os.walk(dest):
        for name in names:
            path = os.path.join(folder, name)
            if not os.path.exists(os.path.join(SOURCE, os.path.relpath(path, dest))):
                os.remove(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kicad", default="10.0", metavar="VERSION")
    ap.add_argument("--dest", metavar="DIR", help="the plugin's own folder; replaced if it holds this plugin")
    ap.add_argument("--link", action="store_true", help="symlink the source instead of copying it")
    args = ap.parse_args()

    dest = os.path.abspath(args.dest or os.path.join(documents(), args.kicad, "plugins", "silktidy"))
    if os.path.islink(dest):
        os.remove(dest)
    elif os.path.exists(dest):
        if identifier(dest) != identifier(SOURCE):
            print(f"{dest} exists and is not this plugin; nothing was changed.", file=sys.stderr)
            return 1
        if args.link:
            shutil.rmtree(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if args.link:
        os.symlink(SOURCE, dest, target_is_directory=True)
        print(f"Linked {dest} -> {SOURCE}")
    else:
        # In place: Windows does not let go of the folder while the plugin's window is open.
        shutil.copytree(SOURCE, dest, ignore=NOT_INSTALLED, dirs_exist_ok=True)
        remove_old_files(dest)
        print(f"Installed into {dest}")
    print('Turn on Preferences > Plugins > "Enable KiCad API", close KiCad completely and start it again.')
    print("No button after a minute? Close KiCad completely and start it once more.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
