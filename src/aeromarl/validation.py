"""Shared validation helpers for configuration and public APIs."""

from __future__ import annotations

import math
from typing import Any


def validate_positive_int(value: Any, label: str) -> int:
    """Return ``value`` as an ``int`` or raise a clear positive-int error."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(value)


def validate_non_negative_int(value: Any, label: str) -> int:
    """Return ``value`` as an ``int`` or raise a clear non-negative-int error."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return int(value)


def validate_finite_number(
    value: Any,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    """Validate a finite numeric value with optional inclusive bounds."""

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be a finite number")
    resolved = float(value)
    if minimum is not None and resolved < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    if maximum is not None and resolved > maximum:
        raise ValueError(f"{label} must be at most {maximum}")
    return resolved
