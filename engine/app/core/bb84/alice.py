"""Alice: the sender in BB84."""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .bases import RngLike, as_binary_array, ensure_rng, random_bases, random_bits
from .states import QubitBatch


class Alice:
    """Generates random bits, picks a random basis for each, and encodes them as qubits."""

    def __init__(self, rng: RngLike = None) -> None:
        self._rng = ensure_rng(rng)
        self._bits: Optional[NDArray[np.uint8]] = None
        self._bases: Optional[NDArray[np.uint8]] = None

    @property
    def bits(self) -> NDArray[np.uint8]:
        """Raw bits from the last preparation (copy)."""
        self._require_prepared()
        return self._bits.copy()

    @property
    def bases(self) -> NDArray[np.uint8]:
        """Bases from the last preparation (copy)."""
        self._require_prepared()
        return self._bases.copy()

    def prepare(self, n: int) -> QubitBatch:
        """Draw ``n`` random bits and bases and return the encoded qubits."""
        return self.prepare_with(random_bits(n, self._rng), random_bases(n, self._rng))

    def prepare_with(self, bits: ArrayLike, bases: ArrayLike) -> QubitBatch:
        """Encode caller-supplied ``bits`` and ``bases`` (useful for tests and demos)."""
        bits_arr = as_binary_array(bits, "bits")
        bases_arr = as_binary_array(bases, "bases")
        batch = QubitBatch.encode(bits_arr, bases_arr)  # validates matching lengths
        self._bits = bits_arr.copy()
        self._bases = bases_arr.copy()
        return batch

    def announce_bases(self) -> NDArray[np.uint8]:
        """Publicly announce the bases used (never the bits)."""
        return self.bases

    def reveal_bits(self, indices: ArrayLike) -> NDArray[np.uint8]:
        """Disclose the raw bits at ``indices`` (e.g. for error-rate sampling)."""
        self._require_prepared()
        return self._bits[np.asarray(indices, dtype=np.intp)]

    def _require_prepared(self) -> None:
        if self._bits is None or self._bases is None:
            raise RuntimeError("Alice has not prepared any qubits yet; call prepare() first")
