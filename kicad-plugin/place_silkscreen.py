"""KiCad action entry point: place the silkscreen texts of the open board."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def complain(text: str) -> None:
    """Without wx there is no window, and pythonw has no console either."""
    print(text, file=sys.stderr)
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "Silktidy", 0x10)


def main() -> None:
    try:
        from silktidy.ui import run
    except ImportError as e:
        complain(f"Silktidy cannot start: {e}.\n\nIt needs kicad-python, numpy and wxPython in the Python that KiCad runs plugins with.")
        return
    run()


if __name__ == "__main__":
    main()
