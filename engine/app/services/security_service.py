"""QBER estimation, security analysis and key validation on top of stored runs."""

from __future__ import annotations

from dataclasses import asdict
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from ..api.schemas.security import (
    KeyValidationOut,
    QberOut,
    SecurityAnalyzeRequest,
    SecurityOut,
    ThresholdsOut,
)
from ..config import Settings
from ..core.post_processing import KeyStore
from ..core.security import (
    QBER_ABORT_THRESHOLD,
    SecurityAnalyzer,
    estimate_qber,
    validate_keys,
)
from ..core.security.qber import DEFAULT_CONFIDENCE
from ..utils.helpers import bitstring_to_array
from .errors import NotFoundError, RequestError
from .simulation_service import SimulationStore


class SecurityService:
    def __init__(self, settings: Settings, simulations: SimulationStore, key_store: KeyStore) -> None:
        self.settings = settings
        self.simulations = simulations
        self.key_store = key_store

    def _resolve(self, req: SecurityAnalyzeRequest) -> Tuple[NDArray[np.uint8], NDArray[np.uint8], float]:
        """Return (alice sample, bob sample, default baseline QBER) for the request."""
        if req.simulation_id is not None:
            sim = self.simulations.get(req.simulation_id)
            return sim.result.alice_sample_bits, sim.result.bob_sample_bits, sim.baseline_qber
        return bitstring_to_array(req.alice_sample), bitstring_to_array(req.bob_sample), 0.0

    def analyze(self, req: SecurityAnalyzeRequest) -> SecurityOut:
        """Full security analysis of a stored simulation or a pair of samples."""
        alice, bob, default_baseline = self._resolve(req)
        baseline = req.settings.expected_noise_qber
        try:
            analyzer = SecurityAnalyzer(
                abort_threshold=req.settings.abort_threshold,
                confidence=req.settings.confidence,
                expected_noise_qber=default_baseline if baseline is None else baseline,
            )
            report = analyzer.analyze_sample(alice, bob)
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
        return SecurityOut(**report.to_dict())

    def qber(self, req: SecurityAnalyzeRequest) -> QberOut:
        """QBER estimate with confidence bounds (no decision)."""
        alice, bob, _ = self._resolve(req)
        try:
            return QberOut(**asdict(estimate_qber(alice, bob, req.settings.confidence)))
        except ValueError as exc:
            raise RequestError(str(exc)) from exc

    def thresholds(self) -> ThresholdsOut:
        return ThresholdsOut(
            abort_threshold=QBER_ABORT_THRESHOLD,
            default_confidence=DEFAULT_CONFIDENCE,
            description=(
                "BB84 yields no secret key once QBER reaches about 11%, where 1 - 2h(e) hits zero "
                "(Shor-Preskill, one-way post-processing)."
            ),
        )

    def key_validation(self, key_id: str) -> KeyValidationOut:
        """Check agreement and randomness of a stored key pair."""
        try:
            kr = self.key_store.get(key_id)
        except KeyError:
            raise NotFoundError(f"no key with id {key_id!r}") from None
        report = validate_keys(kr.alice_key, kr.bob_key, min_length=1)
        return KeyValidationOut(key_id=key_id, **report.to_dict())
