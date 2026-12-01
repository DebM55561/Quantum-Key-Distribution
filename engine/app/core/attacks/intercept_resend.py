"""Intercept-resend attack.

Eve intercepts a qubit, measures it in a basis of her choice, and sends Bob a
fresh qubit prepared in the state she measured.

If Eve guesses the basis (probability 1/2 against random bases) she leaves the
qubit undisturbed; otherwise her measurement is random and the resent state is
in the wrong basis, so Bob errs half the time. Attacking every qubit therefore
induces ``1/2 * 1/2 = 25%`` QBER, and attacking a fraction ``p`` induces
``p / 4``. This is the signature the security analysis looks for.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..bb84.bases import Basis, RngLike, random_bases
from ..bb84.states import QubitBatch
from .base_attack import AttackReport, BaseAttack


class InterceptResendAttack(BaseAttack):
    """Intercept-resend attack: Eve measures each attacked qubit and resends what she saw.

    Attacking every qubit with a random basis induces about 25% QBER.

    Args:
        interception_probability: chance Eve attacks each qubit (1.0 = all).
        eve_basis: ``None`` for a fresh random basis per qubit (the standard
            attack), or ``Basis.RECTILINEAR`` / ``Basis.DIAGONAL`` (or 0 / 1)
            to always measure in one fixed basis.
        rng: seed or ``Generator`` for Eve's randomness.
    """

    name = "intercept_resend"

    def __init__(
        self,
        interception_probability: float = 1.0,
        eve_basis: Optional[int] = None,
        rng: RngLike = None,
    ) -> None:
        super().__init__(rng)
        p = float(interception_probability)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"interception_probability must be in [0, 1], got {p}")
        if eve_basis is not None and eve_basis not in (0, 1):
            raise ValueError(f"eve_basis must be None, 0 or 1, got {eve_basis!r}")
        self.interception_probability = p
        self.eve_basis: Optional[Basis] = None if eve_basis is None else Basis(int(eve_basis))

    @property
    def expected_qber(self) -> float:
        return self.interception_probability / 4.0

    def parameters(self) -> Dict[str, Any]:
        return {
            "interception_probability": self.interception_probability,
            "eve_basis": None if self.eve_basis is None else self.eve_basis.name.lower(),
        }

    def _attack(self, batch: QubitBatch) -> Tuple[QubitBatch, AttackReport]:
        n = len(batch)
        intercepted = self._rng.random(n) < self.interception_probability
        idx = np.flatnonzero(intercepted)
        k = idx.size

        eve_bases = np.zeros(n, dtype=np.uint8)
        eve_bits = np.zeros(n, dtype=np.uint8)
        vectors = batch.vectors.copy()

        if k:
            if self.eve_basis is None:
                chosen = random_bases(k, self._rng)
            else:
                chosen = np.full(k, int(self.eve_basis), dtype=np.uint8)
            caught = QubitBatch(batch.vectors[idx])
            measured = caught.measure(chosen, self._rng)
            vectors[idx] = QubitBatch.encode(measured, chosen).vectors  # resend what she saw
            eve_bases[idx] = chosen
            eve_bits[idx] = measured

        report = AttackReport(self.name, intercepted, eve_bases, eve_bits)
        return QubitBatch(vectors), report
