"""Photon loss and detection for the quantum channel.

A qubit is *detected* with probability ``transmittance * detector_efficiency``.
When it is not, the detector can still fire spuriously (a dark count) with
probability ``dark_count_prob`` per time slot. A dark click carries no
information about Alice's bit, so it is modelled by swapping in a random BB84
state: Bob's outcome is then uniformly random, which gives a 50% error on any
sifted dark count.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..bb84.bases import RngLike, ensure_rng, random_bases, random_bits
from ..bb84.states import QubitBatch, Reception


def fiber_transmittance(length_km: float, attenuation_db_per_km: float = 0.2) -> float:
    """Fraction of photons surviving ``length_km`` of fiber: ``10 ** (-alpha * L / 10)``.

    The default 0.2 dB/km is typical for telecom fiber at 1550 nm.
    """
    if length_km < 0:
        raise ValueError(f"length_km must be non-negative, got {length_km}")
    if attenuation_db_per_km < 0:
        raise ValueError(f"attenuation_db_per_km must be non-negative, got {attenuation_db_per_km}")
    return float(10.0 ** (-attenuation_db_per_km * length_km / 10.0))


def _check_probability(value: float, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return value


@dataclass(frozen=True)
class LossModel:
    """Channel transmittance, detector efficiency and dark counts."""

    transmittance: float = 1.0
    detector_efficiency: float = 1.0
    dark_count_prob: float = 0.0

    def __post_init__(self) -> None:
        _check_probability(self.transmittance, "transmittance")
        _check_probability(self.detector_efficiency, "detector_efficiency")
        _check_probability(self.dark_count_prob, "dark_count_prob")

    @classmethod
    def from_fiber(
        cls,
        length_km: float,
        attenuation_db_per_km: float = 0.2,
        detector_efficiency: float = 1.0,
        dark_count_prob: float = 0.0,
    ) -> "LossModel":
        """Loss model for a fiber link of the given length."""
        return cls(
            transmittance=fiber_transmittance(length_km, attenuation_db_per_km),
            detector_efficiency=detector_efficiency,
            dark_count_prob=dark_count_prob,
        )

    @property
    def detection_probability(self) -> float:
        """Probability that a transmitted photon produces a click."""
        return self.transmittance * self.detector_efficiency

    @property
    def is_lossless(self) -> bool:
        return self.detection_probability == 1.0

    @property
    def expected_detection_rate(self) -> float:
        """Expected fraction of time slots with a click (photon clicks plus dark counts)."""
        p = self.detection_probability
        return p + (1.0 - p) * self.dark_count_prob

    def apply(self, batch: QubitBatch, rng: RngLike = None) -> Reception:
        """Decide which qubits are detected; the batch keeps one entry per qubit."""
        gen = ensure_rng(rng)
        n = len(batch)

        detected = gen.random(n) < self.detection_probability
        if self.dark_count_prob > 0.0:
            dark = ~detected & (gen.random(n) < self.dark_count_prob)
            k = int(dark.sum())
            if k:
                noise_states = QubitBatch.encode(random_bits(k, gen), random_bases(k, gen))
                vecs = batch.vectors.copy()
                vecs[dark] = noise_states.vectors
                batch = QubitBatch(vecs)
            detected = detected | dark
        return Reception(batch, detected)

    def __call__(self, batch: QubitBatch, rng: RngLike = None) -> Reception:
        return self.apply(batch, rng)
