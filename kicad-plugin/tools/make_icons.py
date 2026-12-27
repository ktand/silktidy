"""Generates the toolbar icons (PNG, light and dark, 24 and 48 px).

    python kicad-plugin/tools/make_icons.py

A chip resistor with a line of print above it. Standard library only.
"""

import os
import struct
import zlib

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "icons")
# strokes of "R1" and the outline of the part, on a 24 x 24 raster
INK = [(6, 10, 6, 3), (6, 3, 9.2, 3), (9.2, 3, 10.4, 4.7), (10.4, 4.7, 9.2, 6.4), (9.2, 6.4, 6, 6.4), (8.2, 6.4, 10.6, 10),
       (14.2, 4.8, 16.4, 3), (16.4, 3, 16.4, 10)]
PADS = [(2.5, 14, 7.5, 21), (16.5, 14, 21.5, 21)]
BODY = [(7.5, 14.5, 16.5, 14.5), (7.5, 20.5, 16.5, 20.5)]
THEMES = {"light": ((40, 60, 90), (196, 146, 40)), "dark": ((225, 232, 240), (226, 180, 80))}


def distance(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return ((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2) ** 0.5


def colour_at(x, y, ink, pad):
    if any(a <= x <= c and b <= y <= d for a, b, c, d in PADS):
        return pad
    if any(distance(x, y, *s) <= 0.85 for s in INK) or any(distance(x, y, *s) <= 0.6 for s in BODY):
        return ink
    return None


def pixel(i, j, k, theme, n=6):
    hits = [colour_at((i + (a + 0.5) / n) / k, (j + (b + 0.5) / n) / k, *theme) for a in range(n) for b in range(n)]
    solid = [h for h in hits if h]
    if not solid:
        return (0, 0, 0, 0)
    return (*(sum(h[c] for h in solid) // len(solid) for c in range(3)), 255 * len(solid) // len(hits))


def write_png(path, size, theme):
    k = size / 24
    raw = b"".join(b"\0" + b"".join(bytes(pixel(i, j, k, theme)) for i in range(size)) for j in range(size))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9))
                + chunk(b"IEND", b""))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, theme in THEMES.items():
        for size in (24, 48):
            write_png(os.path.join(OUT, f"silktidy_{name}_{size}.png"), size, theme)
