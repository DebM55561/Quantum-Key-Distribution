"""Noise models for the quantum channel.

Every model is a unitary or random-unitary (Pauli) map applied to a
``QubitBatch``. Each model reports the *expected QBER*: the error probability
on sifted bits, assuming the two bases are used equally often (as in BB84).

For a Pauli channel with probabilities ``px, py, pz``:

* a rectilinear (Z-basis) state is flipped by X or Y, so its error rate is ``px + py``;
* a diagonal (X-basis) state is flipped by Z or Y, so its error rate is ``py + pz``;

averaging over the two bases gives ``(px + 2*py + pz) / 2``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Optional, Tuple

import numpy as np

from ..bb84.bases import RngLike, ensure_rng
from ..bb84.states import QubitBatch


def _check_probability(value: float, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return value


class NoiseModel(ABC):
    """Base class: transforms a batch of qubits, returning a new batch."""

    @abstractmethod
    def apply(self, batch: QubitBatch, rng: RngLike = None) -> QubitBatch:
        """Return the batch after passing through this noise."""

    @property
    def expected_qber(self) -> Optional[float]:
        """Theoretical QBER this noise adds on its own, or None if not defined."""
        return None

    def __call__(self, batch: QubitBatch, rng: RngLike = None) -> QubitBatch:
        return self.apply(batch, rng)


class NoNoise(NoiseModel):
    """Identity: the qubits pass through untouched."""

    def apply(self, batch: QubitBatch, rng: RngLike = None) -> QubitBatch:
        return batch

    @property
    def expected_qber(self) -> float:
        return 0.0

    def __repr__(self) -> str:
        return "NoNoise()"


class PauliNoise(NoiseModel):
    """Independently applies X, Y or Z to each qubit with probabilities ``px``, ``py``, ``pz``."""

    def __init__(self, px: float = 0.0, py: float = 0.0, pz: float = 0.0) -> None:
        self.px = _check_probability(px, "px")
        self.py = _check_probability(py, "py")
        self.pz = _check_probability(pz, "pz")
        if self.px + self.py + self.pz > 1.0 + 1e-12:
            raise ValueError("px + py + pz must not exceed 1")

    @property
    def expected_qber(self) -> float:
        return (self.px + 2.0 * self.py + self.pz) / 2.0

    def apply(self, batch: QubitBatch, rng: RngLike = None) -> QubitBatch:
        vecs = batch.vectors
        draws = ensure_rng(rng).random(len(batch))
        x = draws < self.px
        y = (draws >= self.px) & (draws < self.px + self.py)
        z = (draws >= self.px + self.py) & (draws < self.px + self.py + self.pz)

        out = vecs.copy()
        if x.any():  # X swaps the amplitudes
            out[x] = vecs[x][:, ::-1]
        if y.any():  # Y = [[0, -i], [i, 0]]
            out[y, 0] = -1j * vecs[y, 1]
            out[y, 1] = 1j * vecs[y, 0]
        if z.any():  # Z flips the sign of the |1> amplitude
            out[z, 1] = -vecs[z, 1]
        return QubitBatch(out)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(px={self.px}, py={self.py}, pz={self.pz})"


class BitFlipNoise(PauliNoise):
    """X error with probability ``p``. Hits rectilinear states only (expected QBER ``p / 2``)."""

    def __init__(self, p: float) -> None:
        super().__init__(px=p)
        self.p = self.px

    def __repr__(self) -> str:
        return f"BitFlipNoise(p={self.p})"


class PhaseFlipNoise(PauliNoise):
    """Z error with probability ``p``. Hits diagonal states only (expected QBER ``p / 2``)."""

    def __init__(self, p: float) -> None:
        super().__init__(pz=p)
        self.p = self.pz

    def __repr__(self) -> str:
        return f"PhaseFlipNoise(p={self.p})"


class DepolarizingNoise(PauliNoise):
    """Depolarizing channel: the state is replaced by the maximally mixed state with probability ``p``.

    Equivalent to applying each of X, Y, Z with probability ``p / 4``, so the
    expected QBER is ``p / 2`` in both bases (reaching 0.5 at ``p = 1``).
    """

    def __init__(self, p: float) -> None:
        p = _check_probability(p, "p")
        super().__init__(px=p / 4.0, py=p / 4.0, pz=p / 4.0)
        self.p = p

    @classmethod
    def from_qber(cls, qber: float) -> "DepolarizingNoise":
        """Build the depolarizing channel whose expected QBER is ``qber`` (0 to 0.5)."""
        if not 0.0 <= qber <= 0.5:
            raise ValueError(f"qber must be in [0, 0.5], got {qber}")
        return cls(2.0 * qber)

    def __repr__(self) -> str:
        return f"DepolarizingNoise(p={self.p})"


class MisalignmentNoise(NoiseModel):
    """Systematic polarization misalignment: every qubit is rotated by ``angle`` radians.

    The rotation acts in the plane spanned by the two bases, so a state is
    measured wrongly with probability ``sin^2(angle)`` in *both* bases. This is
    the classic optical-misalignment error source in real QKD links.
    """

    def __init__(self, angle: float) -> None:
        self.angle = float(angle)
        c, s = np.cos(self.angle), np.sin(self.angle)
        self._rotation = np.array([[c, -s], [s, c]], dtype=np.complex128)

    @classmethod
    def from_error_rate(cls, error_rate: float) -> "MisalignmentNoise":
        """Build the rotation whose misalignment error is ``error_rate`` (0 to 1)."""
        error_rate = _check_probability(error_rate, "error_rate")
        return cls(float(np.arcsin(np.sqrt(error_rate))))

    @property
    def expected_qber(self) -> float:
        return float(np.sin(self.angle) ** 2)

    def apply(self, batch: QubitBatch, rng: RngLike = None) -> QubitBatch:
        return QubitBatch(batch.vectors @ self._rotation.T)

    def __repr__(self) -> str:
        return f"MisalignmentNoise(angle={self.angle})"


class CompositeNoise(NoiseModel):
    """Applies several noise models in order."""

    def __init__(self, models: Iterable[NoiseModel]) -> None:
        self.models: Tuple[NoiseModel, ...] = tuple(models)
        for m in self.models:
            if not isinstance(m, NoiseModel):
                raise TypeError(f"expected NoiseModel, got {type(m).__name__}")

    def apply(self, batch: QubitBatch, rng: RngLike = None) -> QubitBatch:
        gen = ensure_rng(rng)
        for model in self.models:
            batch = model.apply(batch, gen)
        return batch

    def __repr__(self) -> str:
        return f"CompositeNoise({list(self.models)!r})"
