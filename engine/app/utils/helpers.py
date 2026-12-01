"""Small helpers shared by the services and API."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.bb84.bases import as_binary_array


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string with second precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    """Random 32-character hex identifier."""
    return uuid.uuid4().hex


def bitstring_to_array(text: str) -> NDArray[np.uint8]:
    """Parse a string of ``0``/``1`` characters into a bit array.

    Raises:
        ValueError: on any other character.
    """
    raw = np.frombuffer(text.encode("ascii", errors="strict"), dtype=np.uint8) - 48
    if raw.size and raw.max() > 1:
        raise ValueError("bit strings may contain only '0' and '1'")
    return raw.astype(np.uint8)


def array_to_bitstring(bits: ArrayLike) -> str:
    """Render a bit array as a string of ``0``/``1`` characters."""
    arr = as_binary_array(bits, "bits")
    return (arr + 48).astype(np.uint8).tobytes().decode("ascii")


def combine_independent_errors(a: float, b: float) -> float:
    """Error rate of two independent bit-flip sources applied in sequence: ``a + b - 2ab``."""
    return a + b - 2.0 * a * b
