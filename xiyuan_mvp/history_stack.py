"""Bounded, branch-aware snapshots of an editor's committed document states."""
from __future__ import annotations

from copy import deepcopy
from typing import Callable, Generic, TypeVar


State = TypeVar("State")


class HistoryStack(Generic[State]):
    """Keep the current state and at most `max_steps` undoable edits.

    Push *after* a completed edit (one pointer stroke, not each mouse move).
    Both storing and restoring use `clone`, so mutable data in a returned
    snapshot never edits history. For image documents a custom clone can
    share immutable registration/panorama buffers and copy just the mask.
    """

    def __init__(self, max_steps: int = 12, *, clone: Callable[[State], State] = deepcopy):
        if type(max_steps) is not int or max_steps < 0:
            raise ValueError("max_steps must be a non-negative integer")
        self._limit = max_steps
        self._clone = clone
        self._states: list[State] = []
        self._cursor = -1

    def __len__(self) -> int:
        return len(self._states)

    @property
    def can_undo(self) -> bool:
        return self._cursor > 0

    @property
    def can_redo(self) -> bool:
        return self._cursor + 1 < len(self._states)

    @property
    def current(self) -> State | None:
        return self._clone(self._states[self._cursor]) if self._cursor >= 0 else None

    def clear(self) -> None:
        self._states.clear()
        self._cursor = -1

    def reset(self, state: State) -> None:
        """Replace the entire timeline when a different document is opened."""
        self._states = [self._clone(state)]
        self._cursor = 0

    def push(self, state: State) -> None:
        snapshot = self._clone(state)  # A failed copy must not destroy redo.
        del self._states[self._cursor + 1:]
        self._states.append(snapshot)
        excess = len(self._states) - self._limit - 1
        if excess > 0:
            del self._states[:excess]
        self._cursor = len(self._states) - 1

    def undo(self) -> State | None:
        if not self.can_undo:
            return None
        restored = self._clone(self._states[self._cursor - 1])
        self._cursor -= 1
        return restored

    def redo(self) -> State | None:
        if not self.can_redo:
            return None
        restored = self._clone(self._states[self._cursor + 1])
        self._cursor += 1
        return restored
