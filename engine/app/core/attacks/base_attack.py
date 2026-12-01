"""Base class and report type for attacks on the quantum channel.

An attack models an eavesdropper (Eve) acting on the qubits in transit: it
receives the batch Alice sent and returns the batch that continues toward Bob.
Each run also produces an ``AttackReport`` recording what Eve did and learned,
so the security analysis can compare her knowledge with the measured QBER.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..bb84.bases import RngLike, as_binary_array, ensure_rng
from ..bb84.states import QubitBatch


@dataclass(frozen=True, eq=False)
class AttackReport:
    """What an attack did to one transmission.

    Attributes:
        attack_name: name of the attack that produced this report.
        intercepted: boolean mask over the transmitted qubits Eve touched.
        eve_bases / eve_bits: Eve's measurement basis and outcome per qubit
            (0 where she did not intercept; use ``intercepted`` to tell).
    """

    attack_name: str
    intercepted: NDArray[np.bool_]
    eve_bases: NDArray[np.uint8]
    eve_bits: NDArray[np.uint8]

    @property
    def num_qubits(self) -> int:
        return int(self.intercepted.size)

    @property
    def num_intercepted(self) -> int:
        return int(self.intercepted.sum())

    @property
    def interception_rate(self) -> float:
        return self.num_intercepted / self.num_qubits if self.num_qubits else 0.0

    def knowledge_mask(self, alice_bases: ArrayLike) -> NDArray[np.bool_]:
        """Positions where Eve *reliably* knows Alice's bit.

        Bases are announced publicly during sifting, so Eve learns which of her
        measurements used Alice's basis. Only those are guaranteed to equal
        Alice's bit; elsewhere her outcome is a coin flip she knows to be
        unreliable.
        """
        a_bases = as_binary_array(alice_bases, "alice_bases")
        if a_bases.size != self.num_qubits:
            raise ValueError("alice_bases must have one entry per transmitted qubit")
        return self.intercepted & (self.eve_bases == a_bases)


class BaseAttack(ABC):
    """Interface every attack implements.

    Subclasses set a unique ``name`` and implement ``_attack``. Calling the
    attack runs it and stores the report in ``last_report``.
    """

    name: ClassVar[str] = "base"

    def __init__(self, rng: RngLike = None) -> None:
        self._rng = ensure_rng(rng)
        self.enabled: bool = True
        self.last_report: Optional[AttackReport] = None

    @abstractmethod
    def _attack(self, batch: QubitBatch) -> Tuple[QubitBatch, AttackReport]:
        """Return the (possibly altered) batch and a report of what happened."""

    @property
    def expected_qber(self) -> Optional[float]:
        """Theoretical QBER this attack induces on a clean channel, if known."""
        return None

    def parameters(self) -> Dict[str, Any]:
        """The attack's configuration, as plain values (for APIs and logs)."""
        return {}

    def apply(self, batch: QubitBatch) -> QubitBatch:
        """Run the attack on ``batch`` and record the report."""
        out, report = self._attack(batch)
        if len(out) != len(batch):
            raise ValueError(f"{self.name} must return as many qubits as it received")
        self.last_report = report
        return out

    __call__ = apply

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "enabled": self.enabled, "parameters": self.parameters()}

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.parameters().items())
        return f"{type(self).__name__}({params})"
