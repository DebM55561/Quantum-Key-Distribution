"""Schemas for configuring and reporting eavesdropping attacks."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class AttackConfig(BaseModel):
    """One attack Eve runs. ``parameters`` are checked against the attack itself."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=64, examples=["intercept_resend"])
    enabled: bool = True
    parameters: Dict[str, Any] = Field(
        default_factory=dict,
        examples=[{"interception_probability": 0.5}],
        description="Constructor arguments of the attack; see GET /api/attacks.",
    )


class AttackParameterInfo(BaseModel):
    name: str
    default: Optional[Any] = None
    annotation: Optional[str] = None


class AttackInfo(BaseModel):
    name: str
    description: str
    parameters: List[AttackParameterInfo]
    default_expected_qber: Optional[float] = Field(
        None, description="QBER the attack adds on a clean channel with its default parameters."
    )


class AttackCatalogResponse(BaseModel):
    attacks: List[AttackInfo]


class AttackValidationResponse(BaseModel):
    valid: bool = True
    name: str
    enabled: bool
    parameters: Dict[str, Any] = Field(description="Parameters as the attack understood them.")
    expected_qber: Optional[float] = None


class AttackReportOut(BaseModel):
    """What one attack did during a simulation."""

    name: str
    enabled: bool
    parameters: Dict[str, Any]
    num_intercepted: int
    interception_rate: float
    eve_reliable_knowledge_fraction: float = Field(
        description="Fraction of the sifted key whose bits Eve knows for certain."
    )
