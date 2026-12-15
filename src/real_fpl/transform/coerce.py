"""Type coercion for FPL's JSON.

FPL returns most numerics as strings ("12.4", "0.0") and uses null liberally for
fields like chance_of_playing. Coerce once, at the boundary, so nothing
downstream has to think about it.
"""

from __future__ import annotations

from typing import Any


def to_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


_TRUE = {"true", "1", "t", "yes"}
_FALSE = {"false", "0", "f", "no"}


def to_bool_int(value: Any) -> int | None:
    """Flags are stored as INTEGER 0/1, not as booleans.

    Strings are parsed, not truth-tested: CSV sources (the historical mirror)
    spell booleans "True"/"False", and bool("False") is True in Python -- plain
    truthiness would silently mark every away match as a home match.
    """
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if s in _TRUE:
            return 1
        if s in _FALSE:
            return 0
        return None
    return 1 if value else 0


def to_str(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None
