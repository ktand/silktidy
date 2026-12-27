"""Options kept with the project, in ``silktidy.json`` beside the board."""

from __future__ import annotations

import json
import os
from typing import Optional

from .model import Options

FILE = "silktidy.json"
NOT_KEPT = ("selected_only",)  # belongs to the moment


def load(folder: str, defaults: Options) -> Options:
    """The project's options over the defaults. A file that cannot be used raises ValueError."""
    path = os.path.join(folder, FILE)
    if not folder or not os.path.isfile(path):
        return defaults
    try:
        with open(path, encoding="utf-8") as f:
            values = json.load(f)
        if not isinstance(values, dict):
            raise ValueError("not a list of settings")
        return defaults.updated({k: v for k, v in values.items() if k not in NOT_KEPT})
    except (OSError, ValueError) as e:
        raise ValueError(f"{FILE} is not used: {e}") from e


def save(folder: str, options: Options) -> Optional[str]:
    path = os.path.join(folder, FILE)
    values = {k: v for k, v in options.to_dict().items() if k not in NOT_KEPT}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(values, f, indent=2)
        f.write("\n")
    return path
