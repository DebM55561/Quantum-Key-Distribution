"""Bob: the receiver in BB84."""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .bases import RngLike, as_binary_array, ensure_rng, random_bases
from .states import QubitBatch, Reception


class Bob:
    """Measures incoming qubits in randomly chosen bases."""

    def __init__(self, rng: RngLike = None) -> None:
        self._rng = ensure_rng(rng)
        self._bases: Optional[NDArray[np.uint8]] = None
        self._results: Optional[NDArray[np.uint8]] = None
        self._detected: Optional[NDArray[np.bool_]] = None

    @property
    def bases(self) -> NDArray[np.uint8]:
        """Measurement bases from the last measurement (copy)."""
        self._require_measured()
        return self._bases.copy()

    @property
    def results(self) -> NDArray[np.uint8]:
        """Measurement outcomes from the last measurement (copy).

        Positions where nothing was detected hold 0 and are meaningless; check
        ``detected`` before using a result.
        """
        self._require_measured()
        return self._results.copy()

    @property
    def detected(self) -> NDArray[np.bool_]:
        """Which time slots produced a detection in the last measurement (copy)."""
        self._require_measured()
        return self._detected.copy()

    def choose_bases(self, n: int) -> NDArray[np.uint8]:
        """Draw ``n`` random measurement bases."""
        return random_bases(n, self._rng)

    def measure(
        self,
        qubits: Union[QubitBatch, Reception],
        bases: Optional[ArrayLike] = None,
        detected: Optional[ArrayLike] = None,
    ) -> NDArray[np.uint8]:
        """Measure ``qubits`` and return the outcome bits.

        Bob picks a basis for every time slot, since he cannot know in advance
        which qubits were lost.

        Args:
            qubits: the received batch, or a ``Reception`` carrying its own
                detection mask.
            bases: optional fixed measurement bases (for tests and demos);
                random bases are drawn when omitted.
            detected: optional detection mask for a bare ``QubitBatch``;
                everything counts as detected when omitted. Not allowed together
                with a ``Reception``.
        """
        if isinstance(qubits, Reception):
            if detected is not None:
                raise ValueError("pass `detected` only with a bare QubitBatch, not a Reception")
            reception = qubits
        else:
            mask = np.ones(len(qubits), dtype=bool) if detected is None else detected
            reception = Reception(qubits, mask)  # validates the mask length

        if bases is None:
            bases_arr = self.choose_bases(len(reception))
        else:
            bases_arr = as_binary_array(bases, "bases")
        results = reception.qubits.measure(bases_arr, self._rng)  # validates length
        results = np.where(reception.detected, results, 0).astype(np.uint8)

        self._bases = bases_arr.copy()
        self._results = results
        self._detected = reception.detected.copy()
        return results.copy()

    def announce_bases(self) -> NDArray[np.uint8]:
        """Publicly announce the measurement bases (never the results)."""
        return self.bases

    def reveal_bits(self, indices: ArrayLike) -> NDArray[np.uint8]:
        """Disclose the measured bits at ``indices`` (e.g. for error-rate sampling)."""
        self._require_measured()
        return self._results[np.asarray(indices, dtype=np.intp)]

    def _require_measured(self) -> None:
        if self._bases is None or self._results is None:
            raise RuntimeError("Bob has not measured any qubits yet; call measure() first")
