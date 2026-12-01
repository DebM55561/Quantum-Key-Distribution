"""Key sifting and test-sample selection for BB84.

After the quantum phase, Alice and Bob publicly compare *bases* (not bits) and
keep only the positions where they matched. Those positions form the sifted key.
They then sacrifice a random subset of it to estimate the error rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .bases import RngLike, as_binary_array, ensure_rng


@dataclass(frozen=True, eq=False)
class SiftResult:
    """Outcome of basis reconciliation.

    Attributes:
        total: number of qubits sent.
        num_detected: how many of them Bob actually detected (all, on a lossless channel).
        matching_mask: boolean mask over all ``total`` positions that were detected
            *and* measured in matching bases.
        indices: positions (into the raw arrays) kept in the sifted key.
        alice_bits / bob_bits: the sifted keys, aligned with ``indices``.
    """

    total: int
    num_detected: int
    matching_mask: NDArray[np.bool_]
    indices: NDArray[np.intp]
    alice_bits: NDArray[np.uint8]
    bob_bits: NDArray[np.uint8]

    def __len__(self) -> int:
        return int(self.indices.size)

    @property
    def sifting_ratio(self) -> float:
        """Fraction of *transmitted* qubits that survived sifting.

        About 0.5 on a lossless channel; about ``0.5 * detection_rate`` with loss.
        """
        return len(self) / self.total if self.total else 0.0

    @property
    def detection_rate(self) -> float:
        """Fraction of transmitted qubits that Bob detected."""
        return self.num_detected / self.total if self.total else 0.0


def sift(
    alice_bases: ArrayLike,
    bob_bases: ArrayLike,
    alice_bits: ArrayLike,
    bob_bits: ArrayLike,
    detected: Optional[ArrayLike] = None,
) -> SiftResult:
    """Keep only positions where Bob detected a qubit and the bases agree.

    ``detected`` is Bob's detection mask (one boolean per transmitted qubit);
    when omitted every qubit counts as detected.
    """
    a_bases = as_binary_array(alice_bases, "alice_bases")
    b_bases = as_binary_array(bob_bases, "bob_bases")
    a_bits = as_binary_array(alice_bits, "alice_bits")
    b_bits = as_binary_array(bob_bits, "bob_bits")

    sizes = {a_bases.size, b_bases.size, a_bits.size, b_bits.size}
    if len(sizes) != 1:
        raise ValueError(
            "alice_bases, bob_bases, alice_bits and bob_bits must all have the same length"
        )

    if detected is None:
        det = np.ones(a_bases.size, dtype=bool)
    else:
        det = np.asarray(detected, dtype=bool)
        if det.shape != a_bases.shape:
            raise ValueError("detected must have one entry per transmitted qubit")

    mask = (a_bases == b_bases) & det
    indices = np.flatnonzero(mask)
    return SiftResult(
        total=int(a_bases.size),
        num_detected=int(det.sum()),
        matching_mask=mask,
        indices=indices,
        alice_bits=a_bits[indices],
        bob_bits=b_bits[indices],
    )


def split_sample(
    n: int, sample_fraction: float, rng: RngLike = None
) -> Tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Randomly split ``n`` sifted positions into (sample, remaining-key) index arrays.

    Both arrays are sorted and disjoint, and together cover ``range(n)``. The
    sample size is ``round(n * sample_fraction)``.

    Raises:
        ValueError: if ``n`` is negative or ``sample_fraction`` is outside [0, 1].
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if not 0.0 <= sample_fraction <= 1.0:
        raise ValueError(f"sample_fraction must be in [0, 1], got {sample_fraction}")

    k = min(n, int(round(n * sample_fraction)))
    gen = ensure_rng(rng)
    sample = np.sort(gen.choice(n, size=k, replace=False)).astype(np.intp)
    key = np.setdiff1d(np.arange(n, dtype=np.intp), sample, assume_unique=True)
    return sample, key
