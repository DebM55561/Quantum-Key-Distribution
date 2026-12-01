"""Qubit state model for BB84.

A ``QubitBatch`` holds ``n`` single-qubit pure states as an ``(n, 2)`` array of
complex amplitudes ``[<0|psi>, <1|psi>]``. Keeping real state vectors (rather
than just ``(bit, basis)`` labels) means later phases can apply noise or an
eavesdropper's operations without changing this representation.

Measurement follows the Born rule: for a state ``psi`` measured in a basis
``{|b0>, |b1>}``, outcome 0 occurs with probability ``|<b0|psi>|^2``. Matching
the preparation basis gives a deterministic result; the conjugate basis gives a
fair coin flip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .bases import RngLike, as_binary_array, ensure_rng

_SQRT_HALF = 1.0 / np.sqrt(2.0)

# _BASIS_VECTORS[basis, bit] -> amplitude vector of the basis state.
#   basis 0 (rectilinear): |0> = (1, 0),  |1> = (0, 1)
#   basis 1 (diagonal):    |+> = (1, 1)/sqrt2,  |-> = (1, -1)/sqrt2
_BASIS_VECTORS: NDArray[np.complex128] = np.array(
    [
        [[1.0, 0.0], [0.0, 1.0]],
        [[_SQRT_HALF, _SQRT_HALF], [_SQRT_HALF, -_SQRT_HALF]],
    ],
    dtype=np.complex128,
)

_STATE_LABELS = {
    (0, 0): "|0>",
    (0, 1): "|1>",
    (1, 0): "|+>",
    (1, 1): "|->",
}

# Probabilities within this distance of 0 or 1 are snapped, so floating-point
# rounding (e.g. 0.9999999999999998) can never produce a spurious outcome.
_PROB_EPS = 1e-12


def basis_vectors(basis: int) -> NDArray[np.complex128]:
    """Return the ``(2, 2)`` array ``[|b0>, |b1>]`` for ``basis`` (0 or 1)."""
    if basis not in (0, 1):
        raise ValueError(f"basis must be 0 or 1, got {basis!r}")
    return _BASIS_VECTORS[int(basis)].copy()


def state_label(bit: int, basis: int) -> str:
    """Ket label for the state encoding ``bit`` in ``basis``: ``|0>``, ``|1>``, ``|+>`` or ``|->``."""
    try:
        return _STATE_LABELS[(int(basis), int(bit))]
    except KeyError:
        raise ValueError(f"invalid (bit, basis) = ({bit!r}, {basis!r})") from None


@dataclass(frozen=True, eq=False)
class QubitBatch:
    """A batch of ``n`` single-qubit pure states, shape ``(n, 2)``, dtype complex128."""

    vectors: NDArray[np.complex128]

    def __post_init__(self) -> None:
        vecs = np.asarray(self.vectors, dtype=np.complex128)
        if vecs.ndim != 2 or vecs.shape[1] != 2:
            raise ValueError(f"vectors must have shape (n, 2), got {vecs.shape}")
        norms = np.linalg.norm(vecs, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-9):
            raise ValueError("every state vector must be normalized")
        object.__setattr__(self, "vectors", vecs)

    def __len__(self) -> int:
        return self.vectors.shape[0]

    @classmethod
    def encode(cls, bits: ArrayLike, bases: ArrayLike) -> "QubitBatch":
        """Prepare the BB84 states encoding ``bits`` in ``bases``."""
        bits_arr = as_binary_array(bits, "bits")
        bases_arr = as_binary_array(bases, "bases")
        if bits_arr.shape != bases_arr.shape:
            raise ValueError(
                f"bits and bases must have the same length "
                f"({bits_arr.size} != {bases_arr.size})"
            )
        return cls(_BASIS_VECTORS[bases_arr, bits_arr])

    def copy(self) -> "QubitBatch":
        return QubitBatch(self.vectors.copy())

    def probability_zero(self, bases: ArrayLike) -> NDArray[np.float64]:
        """Probability of measuring outcome 0 for each qubit in the given bases."""
        bases_arr = as_binary_array(bases, "bases")
        if bases_arr.size != len(self):
            raise ValueError(
                f"need one measurement basis per qubit ({bases_arr.size} != {len(self)})"
            )
        zero_states = _BASIS_VECTORS[bases_arr, 0]  # |b0> for each qubit
        amp0 = np.einsum("ni,ni->n", zero_states.conj(), self.vectors)
        p0 = np.abs(amp0) ** 2
        p0 = np.where(p0 < _PROB_EPS, 0.0, p0)
        p0 = np.where(p0 > 1.0 - _PROB_EPS, 1.0, p0)
        return p0

    def measure(self, bases: ArrayLike, rng: RngLike = None) -> NDArray[np.uint8]:
        """Measure each qubit in its given basis and return the outcomes as bits."""
        p0 = self.probability_zero(bases)
        draws = ensure_rng(rng).random(p0.size)
        return (draws >= p0).astype(np.uint8)


@dataclass(frozen=True, eq=False)
class Reception:
    """What Bob's side of a channel delivers: the qubits plus a detection mask.

    The batch always keeps one entry per transmitted qubit so positions stay
    aligned with Alice's. ``detected[i]`` is False when qubit ``i`` was lost (or
    produced no detector click); the state stored at such a position is a
    placeholder and Bob's result there is meaningless.
    """

    qubits: QubitBatch
    detected: NDArray[np.bool_]

    def __post_init__(self) -> None:
        mask = np.asarray(self.detected, dtype=bool)
        if mask.ndim != 1 or mask.size != len(self.qubits):
            raise ValueError(
                f"detected must be 1-D with one entry per qubit "
                f"(got shape {mask.shape} for {len(self.qubits)} qubits)"
            )
        object.__setattr__(self, "detected", mask)

    def __len__(self) -> int:
        return len(self.qubits)

    @classmethod
    def all_detected(cls, qubits: QubitBatch) -> "Reception":
        """Wrap ``qubits`` as a loss-free reception (every qubit detected)."""
        return cls(qubits, np.ones(len(qubits), dtype=bool))

    @property
    def num_detected(self) -> int:
        return int(self.detected.sum())
