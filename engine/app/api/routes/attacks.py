"""Discover and validate eavesdropping attacks (Eve's configuration)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ...services.container import ServiceContainer
from ..deps import get_container
from ..schemas.attack import AttackCatalogResponse, AttackConfig, AttackValidationResponse

router = APIRouter(prefix="/attacks", tags=["attacks"])


@router.get("", response_model=AttackCatalogResponse, summary="List available attacks")
def list_attacks(c: ServiceContainer = Depends(get_container)) -> AttackCatalogResponse:
    """Every attack Eve can run, with its parameters and defaults."""
    return c.simulation.attack_catalog()


@router.post("/validate", response_model=AttackValidationResponse, summary="Validate an attack configuration")
def validate_attack(cfg: AttackConfig, c: ServiceContainer = Depends(get_container)) -> AttackValidationResponse:
    """Check a configuration and report the QBER it should induce, without running a simulation."""
    return c.simulation.validate_attack(cfg)
