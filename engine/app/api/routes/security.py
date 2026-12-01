"""QBER estimation, security analysis and key validation."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ...services.container import ServiceContainer
from ..deps import get_container
from ..schemas.security import (
    KeyValidationOut,
    QberOut,
    SecurityAnalyzeRequest,
    SecurityOut,
    ThresholdsOut,
)

router = APIRouter(prefix="/security", tags=["security"])


@router.get("/thresholds", response_model=ThresholdsOut, summary="Security thresholds in use")
def thresholds(c: ServiceContainer = Depends(get_container)) -> ThresholdsOut:
    return c.security.thresholds()


@router.post("/qber", response_model=QberOut, summary="Estimate the QBER with confidence bounds")
def estimate_qber(req: SecurityAnalyzeRequest, c: ServiceContainer = Depends(get_container)) -> QberOut:
    """Provide a `simulation_id`, or both copies of a disclosed sample as bit strings."""
    return c.security.qber(req)


@router.post("/analyze", response_model=SecurityOut, summary="Decide whether the channel is secure")
def analyze(req: SecurityAnalyzeRequest, c: ServiceContainer = Depends(get_container)) -> SecurityOut:
    """Secure, inconclusive or insecure, plus whether eavesdropping is suspected and how much of the
    traffic an intercept-resend attacker would have had to touch to explain the error rate."""
    return c.security.analyze(req)


@router.get("/keys/{key_id}/validation", response_model=KeyValidationOut, summary="Validate a stored key")
def validate_key(key_id: str, c: ServiceContainer = Depends(get_container)) -> KeyValidationOut:
    """Check that Alice's and Bob's copies agree and that the key passes NIST randomness tests."""
    return c.security.key_validation(key_id)
