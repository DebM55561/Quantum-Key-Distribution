"""Bases and randomness helpers for the BB84 protocol.

BB84 uses two conjugate bases:

* RECTILINEAR (the "Z" basis, drawn as ``+``): ``|0>`` encodes bit 0 and
  ``|1>`` encodes bit 1.
* DIAGONAL (the "X" basis, drawn as ``x``): ``|+>`` encodes bit 0 and
  ``|->`` encodes bit 1.

Bases and bits are stored as 1-D ``uint8`` arrays holding only 0 and 1. All
randomness flows through a ``numpy.random.Generator`` so runs are reproducible.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Anything accepted wherever a source of randomness is needed:
#   None            -> fresh, OS-seeded generator
#   int             -> seed for a new generator
#   Generator       -> used as is (shared state)
RngLike = Union[None, int, np.random.Generator]


class Basis(IntEnum):
    """The two BB84 preparation/measurement bases."""

    RECTILINEAR = 0  # Z basis: |0>, |1>
    DIAGONAL = 1  # X basis: |+>, |->

    @property
    def symbol(self) -> str:
        """Single-character symbol: ``+`` (rectilinear) or ``x`` (diagonal)."""
        return "+" if self is Basis.RECTILINEAR else "x"


def ensure_rng(rng: RngLike = None) -> np.random.Generator:
    """Return a ``Generator`` from ``None``, an integer seed, or a ``Generator``."""
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def as_binary_array(values: ArrayLike, name: str = "values") -> NDArray[np.uint8]:
    """Validate ``values`` as a 1-D array of 0/1 and return it as ``uint8``.

    Raises:
        ValueError: if the input is not 1-D or contains anything but 0 and 1.
    """
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size and not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return arr.astype(np.uint8, copy=False)


def _check_length(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"n must be an integer, got {type(n).__name__}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    return int(n)


def random_bits(n: int, rng: RngLike = None) -> NDArray[np.uint8]:
    """Return ``n`` uniformly random bits."""
    n = _check_length(n)
    return ensure_rng(rng).integers(0, 2, size=n, dtype=np.uint8)


def random_bases(n: int, rng: RngLike = None) -> NDArray[np.uint8]:
    """Return ``n`` uniformly random basis choices (0 = rectilinear, 1 = diagonal)."""
    n = _check_length(n)
    return ensure_rng(rng).integers(0, 2, size=n, dtype=np.uint8)


def bases_to_symbols(bases: ArrayLike) -> str:
    """Render a basis array as a string of ``+`` / ``x`` (handy for logs and UIs)."""
    arr = as_binary_array(bases, "bases")
    return "".join(Basis(int(b)).symbol for b in arr)
