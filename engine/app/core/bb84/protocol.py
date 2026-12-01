"""End-to-end BB84 run: prepare, transmit, measure, sift, sample.

By default the run uses an ideal channel. A noisy/lossy channel or an
eavesdropper plugs in through the ``transmit`` hook: any callable that takes the
``QubitBatch`` Alice sent and returns what Bob receives, either a ``QubitBatch``
(everything detected) or a ``Reception`` (qubits plus a detection mask). The
result must keep one entry per transmitted qubit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Union

import numpy as np
from numpy.typing import NDArray

from .alice import Alice
from .bases import RngLike, ensure_rng
from .bob import Bob
from .sifting import SiftResult, sift, split_sample
from .states import QubitBatch, Reception

TransmitFn = Callable[[QubitBatch], Union[QubitBatch, Reception]]


@dataclass(frozen=True, eq=False)
class BB84Result:
    """Everything produced by one protocol run.

    ``sample_indices`` and ``key_indices`` index into the *sifted* key (not the
    raw transmission); map back to raw positions with ``sift.indices``.
    """

    num_qubits: int
    alice_bits: NDArray[np.uint8]
    alice_bases: NDArray[np.uint8]
    bob_bases: NDArray[np.uint8]
    bob_bits: NDArray[np.uint8]
    detected: NDArray[np.bool_]
    sift: SiftResult
    sample_indices: NDArray[np.intp]
    key_indices: NDArray[np.intp]
    alice_sample_bits: NDArray[np.uint8]
    bob_sample_bits: NDArray[np.uint8]
    alice_key: NDArray[np.uint8]
    bob_key: NDArray[np.uint8]

    @property
    def sifted_length(self) -> int:
        return len(self.sift)

    @property
    def sifting_ratio(self) -> float:
        return self.sift.sifting_ratio

    @property
    def detection_rate(self) -> float:
        return self.sift.detection_rate

    @property
    def key_length(self) -> int:
        return int(self.alice_key.size)


class BB84Protocol:
    """Orchestrates a BB84 exchange between Alice and Bob.

    Args:
        num_qubits: number of qubits Alice sends.
        sample_fraction: fraction of the sifted key disclosed for error estimation.
        rng: seed or ``Generator``. Alice, Bob and the sampler each get an
            independent child stream, so a seed makes the whole run reproducible.
        transmit: optional channel hook (see module docstring); ideal if omitted.
    """

    def __init__(
        self,
        num_qubits: int,
        sample_fraction: float = 0.1,
        rng: RngLike = None,
        transmit: Optional[TransmitFn] = None,
    ) -> None:
        if isinstance(num_qubits, bool) or not isinstance(num_qubits, (int, np.integer)):
            raise TypeError("num_qubits must be an integer")
        if num_qubits <= 0:
            raise ValueError("num_qubits must be positive")
        if not 0.0 <= sample_fraction <= 1.0:
            raise ValueError("sample_fraction must be in [0, 1]")

        self.num_qubits = int(num_qubits)
        self.sample_fraction = float(sample_fraction)
        self._transmit: TransmitFn = transmit if transmit is not None else (lambda q: q)

        alice_rng, bob_rng, self._rng = ensure_rng(rng).spawn(3)
        self.alice = Alice(alice_rng)
        self.bob = Bob(bob_rng)

    def run(self) -> BB84Result:
        """Execute one full exchange and return its result."""
        sent = self.alice.prepare(self.num_qubits)
        received = self._transmit(sent)
        reception = received if isinstance(received, Reception) else Reception.all_detected(received)
        if len(reception) != self.num_qubits:
            raise ValueError(
                f"transmit must return {self.num_qubits} qubits, got {len(reception)}"
            )

        bob_bits = self.bob.measure(reception)
        alice_bits, alice_bases = self.alice.bits, self.alice.bases
        bob_bases = self.bob.bases

        sifted = sift(alice_bases, bob_bases, alice_bits, bob_bits, detected=reception.detected)
        sample_idx, key_idx = split_sample(len(sifted), self.sample_fraction, self._rng)

        return BB84Result(
            num_qubits=self.num_qubits,
            alice_bits=alice_bits,
            alice_bases=alice_bases,
            bob_bases=bob_bases,
            bob_bits=bob_bits,
            detected=reception.detected.copy(),
            sift=sifted,
            sample_indices=sample_idx,
            key_indices=key_idx,
            alice_sample_bits=sifted.alice_bits[sample_idx],
            bob_sample_bits=sifted.bob_bits[sample_idx],
            alice_key=sifted.alice_bits[key_idx],
            bob_key=sifted.bob_bits[key_idx],
        )
