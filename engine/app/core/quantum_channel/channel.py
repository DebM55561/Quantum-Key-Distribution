"""The quantum channel connecting Alice to Bob.

A ``QuantumChannel`` first applies a noise model to the qubits (what happens
in transit) and then a loss model (which qubits Bob actually detects). With no
arguments it is ideal: no noise, no loss.

It is callable, so it plugs straight into the protocol's ``transmit`` hook::

    channel = QuantumChannel.from_fiber(25, noise=DepolarizingNoise(0.05), rng=1)
    result = BB84Protocol(10_000, rng=2, transmit=channel).run()
"""

from __future__ import annotations

from typing import Optional

from ..bb84.bases import RngLike, ensure_rng
from ..bb84.states import QubitBatch, Reception
from .noise import NoiseModel, NoNoise
from .transmission import LossModel


class QuantumChannel:
    """Noise followed by loss/detection, with its own seedable randomness."""

    def __init__(
        self,
        loss: Optional[LossModel] = None,
        noise: Optional[NoiseModel] = None,
        rng: RngLike = None,
    ) -> None:
        self.loss = loss if loss is not None else LossModel()
        self.noise = noise if noise is not None else NoNoise()
        self._rng = ensure_rng(rng)

    @classmethod
    def from_fiber(
        cls,
        length_km: float,
        attenuation_db_per_km: float = 0.2,
        detector_efficiency: float = 1.0,
        dark_count_prob: float = 0.0,
        noise: Optional[NoiseModel] = None,
        rng: RngLike = None,
    ) -> "QuantumChannel":
        """Channel for a fiber link of ``length_km`` with optional noise."""
        loss = LossModel.from_fiber(
            length_km, attenuation_db_per_km, detector_efficiency, dark_count_prob
        )
        return cls(loss=loss, noise=noise, rng=rng)

    @property
    def is_ideal(self) -> bool:
        return (
            isinstance(self.noise, NoNoise)
            and self.loss.is_lossless
            and self.loss.dark_count_prob == 0.0
        )

    def transmit(self, batch: QubitBatch) -> Reception:
        """Send ``batch`` through the channel and return what Bob receives."""
        noisy = self.noise.apply(batch, self._rng)
        return self.loss.apply(noisy, self._rng)

    __call__ = transmit

    def __repr__(self) -> str:
        return f"QuantumChannel(loss={self.loss!r}, noise={self.noise!r})"
