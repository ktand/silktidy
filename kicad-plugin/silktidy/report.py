"""The outcome in words."""

from __future__ import annotations

from collections import Counter
from typing import List, Tuple

from .model import Board, Result


def rows(board: Board, result: Result) -> List[Tuple[int, str, str, bool]]:
    """Text index, name, what happened, and whether to look at it; those first."""
    out = []
    for i, p in result.placements.items():
        t = board.texts[i]
        if p.status == "unplaced":
            out.append((0, i, f"Left where it was: {p.reason}"))
        elif p.status == "hidden":
            out.append((0, i, f"Hidden: {p.reason}"))
        elif p.under_body:
            out.append((1, i, "Under its component"))
        elif p.reason:
            out.append((1, i, p.reason[0].upper() + p.reason[1:]))
        elif p.shrunk < 0.999:
            out.append((2, i, f"Smaller: {p.size[1]:.2f} mm high ({p.shrunk:.0%})"))
        else:
            out.append((4, i, "Already good, not moved" if p.status == "kept" else "Placed"))
    out += [(3, i, f"Not changed: {why}") for i, why in result.skipped.items()]
    out.sort(key=lambda r: (r[0], board.texts[r[1]].surface, natural(board.texts[r[1]].name)))
    return [(i, board.texts[i].name, what, rank < 2) for rank, i, what in out]


def natural(name: str):
    """Sorts R2 before R10."""
    parts, digits = [], ""
    for c in name + " ":
        if c.isdigit():
            digits += c
            continue
        if digits:
            parts.append((0, int(digits), ""))
            digits = ""
        parts.append((1, 0, c))
    return parts


def summary(result: Result, selected_only: bool = False) -> str:
    if not result.placements:
        if result.skipped:
            return f"No texts to place; {skipped(result)}."
        if selected_only:
            return "None of these texts belong to what is selected in KiCad."
        return "No texts to place. Choose what to place on the left."
    small = sum(p.status == "placed" and p.shrunk < 0.999 for p in result.placements.values())
    doubtful = sum(p.status == "placed" and bool(p.reason or p.under_body) for p in result.placements.values())
    parts = [f"{result.count('placed')} placed" + (f" ({small} smaller)" if small else "")]
    if result.count("kept"):
        parts.append(f"{result.count('kept')} already good")
    if result.count("unplaced", "hidden"):
        parts.append(f"{result.count('unplaced', 'hidden')} without room")
    if doubtful:
        parts.append(f"{doubtful} to check")
    if result.skipped:
        parts.append(skipped(result))
    return f"{', '.join(parts)}. Texts that touch something: {result.before} before, {result.after} after."


def skipped(result: Result) -> str:
    return ", ".join(f"{n} not changed ({why})" for why, n in Counter(result.skipped.values()).most_common())
