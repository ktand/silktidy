"""Requests to a KiCad that is busy or does not answer in time.

KiCad answers "busy" while it works and not at all while its window is blocked;
kipy then gives up with a timeout, but KiCad still carries the request out. So
only reads are sent again after a timeout. A change of the board is one commit:
it is on the board or not.
"""

from __future__ import annotations

import time
import uuid
from typing import Callable, TypeVar

from kipy.errors import ApiError
from kipy.errors import ConnectionError as KiCadConnectionError

REQUEST_TIMEOUT_MS = 30_000  # kipy's own 2 s is short for a large board
T = TypeVar("T")


def is_busy(e: Exception) -> bool:
    """Also right after a board was opened: "not ready to reply"."""
    return isinstance(e, ApiError) and any(s in str(e).lower() for s in ("busy", "not ready"))


def is_timeout(e: Exception) -> bool:
    return isinstance(e, KiCadConnectionError) and "timed out" in str(e).lower()


def ask(fn: Callable[[], T], timeout_s: float = 90.0, again: bool = True) -> T:
    """Calls ``fn``, again while KiCad is busy and, for reads, after a timeout."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - kipy raises ApiError with a busy status
            if not (is_busy(e) or (again and is_timeout(e))) or time.monotonic() > deadline:
                raise
            time.sleep(0.3)


def _begin(board):
    try:
        return ask(board.begin_commit, again=False)
    except Exception as e:  # noqa: BLE001
        if not is_timeout(e):
            raise
        # the commit is open under an id that never arrived, and a client has
        # one at a time: go on as another client
        board.client._client_name = f"silktidy-{uuid.uuid4().hex[:8]}"
        return ask(board.begin_commit, again=False)


def committed(board, message: str, change: Callable[[], T]) -> T:
    """Runs ``change`` as one undo step. If it fails the board is as before."""
    commit = _begin(board)
    try:
        value = change()
    except Exception as failure:  # noqa: BLE001
        try:
            ask(lambda: board.drop_commit(commit), again=False)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f'"{message}" failed ({failure}) and could not be taken back ({e}); use Undo in KiCad') from failure
        raise
    try:
        ask(lambda: board.push_commit(commit, message), again=False)
    except Exception as e:  # noqa: BLE001
        if is_timeout(e):
            raise RuntimeError(f'KiCad does not answer; "{message}" may still appear on the board (Undo takes it back)') from e
        raise
    return value
