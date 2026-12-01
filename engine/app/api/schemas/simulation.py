"""Schemas for running BB84 simulations."""

from __future__ import annotations

from typing import Annotated, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .attack import AttackConfig, AttackReportOut
from .security import AnalyzerSettings, QberOut, SecurityOut


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------------- noise
class NoNoiseConfig(_Strict):
    type: Literal["none"]


class BitFlipConfig(_Strict):
    type: Literal["bit_flip"]
    p: float = Field(..., ge=0.0, le=1.0)


class PhaseFlipConfig(_Strict):
    type: Literal["phase_flip"]
    p: float = Field(..., ge=0.0, le=1.0)


class DepolarizingConfig(_Strict):
    """Give exactly one of ``p`` (depolarizing probability) or ``qber`` (target QBER = p / 2)."""

    type: Literal["depolarizing"]
    p: Optional[float] = Field(None, ge=0.0, le=1.0)
    qber: Optional[float] = Field(None, ge=0.0, le=0.5)

    @model_validator(mode="after")
    def _exactly_one(self) -> "DepolarizingConfig":
        if (self.p is None) == (self.qber is None):
            raise ValueError("provide exactly one of 'p' or 'qber'")
        return self


class PauliConfig(_Strict):
    type: Literal["pauli"]
    px: float = Field(0.0, ge=0.0, le=1.0)
    py: float = Field(0.0, ge=0.0, le=1.0)
    pz: float = Field(0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _sum(self) -> "PauliConfig":
        if self.px + self.py + self.pz > 1.0 + 1e-12:
            raise ValueError("px + py + pz must not exceed 1")
        return self


class MisalignmentConfig(_Strict):
    """Give exactly one of ``angle_degrees`` or ``error_rate`` (= sin^2 of the angle)."""

    type: Literal["misalignment"]
    angle_degrees: Optional[float] = Field(None, ge=-180.0, le=180.0)
    error_rate: Optional[float] = Field(None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _exactly_one(self) -> "MisalignmentConfig":
        if (self.angle_degrees is None) == (self.error_rate is None):
            raise ValueError("provide exactly one of 'angle_degrees' or 'error_rate'")
        return self


NoiseConfig = Annotated[
    Union[NoNoiseConfig, BitFlipConfig, PhaseFlipConfig, DepolarizingConfig, PauliConfig, MisalignmentConfig],
    Field(discriminator="type"),
]


class ChannelConfig(_Strict):
    fiber_length_km: float = Field(0.0, ge=0.0, le=1000.0)
    attenuation_db_per_km: float = Field(0.2, ge=0.0, le=10.0)
    detector_efficiency: float = Field(1.0, ge=0.0, le=1.0)
    dark_count_prob: float = Field(0.0, ge=0.0, le=1.0, description="Chance of a spurious click per empty slot.")
    noise: List[NoiseConfig] = Field(default_factory=list, max_length=10, description="Applied in order.")


# ------------------------------------------------------------------ request
class SimulationRequest(_Strict):
    num_qubits: int = Field(10_000, ge=1, le=10_000_000, description="The server may enforce a lower limit.")
    sample_fraction: float = Field(0.1, ge=0.0, le=1.0, description="Share of the sifted key disclosed for QBER.")
    seed: Optional[int] = Field(None, ge=0, le=2**63 - 1, description="Makes the run reproducible.")
    channel: ChannelConfig = Field(default_factory=ChannelConfig)
    attacks: List[AttackConfig] = Field(default_factory=list, max_length=10, description="Eve, in order.")
    analyzer: AnalyzerSettings = Field(default_factory=AnalyzerSettings)
    generate_key: bool = Field(True, description="Also run error correction and privacy amplification.")


# ----------------------------------------------------------------- response
class CountsOut(BaseModel):
    num_qubits: int
    detected: int
    sifted: int
    sample: int
    key: int = Field(description="Sifted bits left after the QBER sample was removed.")


class ExpectedOut(BaseModel):
    detection_rate: float
    noise_qber: float = Field(description="Baseline QBER from channel noise and dark counts.")
    attack_qber: Optional[float] = Field(None, description="QBER from a single enabled attack, if known.")


class ReconciliationOut(BaseModel):
    leaked_bits: int
    bit_flips: int
    initial_errors: int
    residual_errors: int
    passes: int
    block_sizes: List[int]
    efficiency: Optional[float]


class KeyOut(BaseModel):
    """Outcome of key distillation. Key bits are never included; use ``key_id``."""

    status: str
    success: bool
    reasons: List[str]
    key_id: Optional[str]
    raw_key_length: int
    final_key_length: int
    secret_key_rate: float
    leaked_bits: int
    verification_passed: Optional[bool]
    reconciliation: Optional[ReconciliationOut]


class SimulationResponse(BaseModel):
    simulation_id: str
    created_at: str
    config: SimulationRequest
    counts: CountsOut
    detection_rate: float
    sifting_ratio: float
    ground_truth_qber: Optional[float] = Field(
        None, description="Actual error rate of the whole sifted key; only a simulator can know it."
    )
    expected: ExpectedOut
    qber: Optional[QberOut]
    security: Optional[SecurityOut]
    key: Optional[KeyOut]
    attacks: List[AttackReportOut]


class SimulationSummary(BaseModel):
    simulation_id: str
    created_at: str
    num_qubits: int
    attacked: bool
    qber: Optional[float]
    security_status: Optional[str]
    key_id: Optional[str]


class SimulationListResponse(BaseModel):
    simulations: List[SimulationSummary]
