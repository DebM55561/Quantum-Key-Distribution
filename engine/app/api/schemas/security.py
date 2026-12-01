"""Schemas for QBER estimation and security analysis."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_SAMPLE_BITS = 5_000_000


class AnalyzerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    abort_threshold: float = Field(0.11, gt=0.0, lt=0.5, description="Reject the key above this QBER.")
    confidence: float = Field(0.99, gt=0.0, lt=1.0, description="Confidence level of the QBER bounds.")
    expected_noise_qber: Optional[float] = Field(
        None,
        ge=0.0,
        lt=0.5,
        description=(
            "QBER the honest channel should produce. Defaults to the value implied by the "
            "simulation's channel, or 0 when analyzing raw samples."
        ),
    )


class QberOut(BaseModel):
    sample_size: int
    num_errors: int
    qber: float
    confidence: float
    ci_low: float
    ci_high: float
    upper_bound: float


class SecurityOut(BaseModel):
    status: str = Field(description="secure, inconclusive or insecure")
    secure: bool
    should_abort: bool
    qber: float
    sample_size: int
    num_errors: int
    confidence: float
    ci_low: float
    ci_high: float
    upper_bound: float
    abort_threshold: float
    expected_noise_qber: float
    excess_qber: float
    eavesdropping_suspected: bool
    estimated_interception_fraction: float
    secret_key_fraction: float
    conservative_secret_key_fraction: float
    reasons: List[str]


class SecurityAnalyzeRequest(BaseModel):
    """Analyze a stored simulation, or two raw copies of a disclosed sample."""

    model_config = ConfigDict(extra="forbid")

    simulation_id: Optional[str] = None
    alice_sample: Optional[str] = Field(None, pattern=r"^[01]+$", max_length=MAX_SAMPLE_BITS)
    bob_sample: Optional[str] = Field(None, pattern=r"^[01]+$", max_length=MAX_SAMPLE_BITS)
    settings: AnalyzerSettings = Field(default_factory=AnalyzerSettings)

    @model_validator(mode="after")
    def _one_source(self) -> "SecurityAnalyzeRequest":
        has_samples = self.alice_sample is not None or self.bob_sample is not None
        if self.simulation_id is not None and has_samples:
            raise ValueError("give either simulation_id or both samples, not both")
        if self.simulation_id is None:
            if self.alice_sample is None or self.bob_sample is None:
                raise ValueError("give simulation_id, or both alice_sample and bob_sample")
            if len(self.alice_sample) != len(self.bob_sample):
                raise ValueError("alice_sample and bob_sample must have the same length")
        return self


class ThresholdsOut(BaseModel):
    abort_threshold: float
    default_confidence: float
    description: str


class KeyValidationOut(BaseModel):
    key_id: str
    alice_length: int
    bob_length: int
    min_length: int
    length_ok: bool
    keys_match: bool
    num_mismatches: Optional[int]
    hash_match: bool
    monobit_p_value: Optional[float]
    runs_p_value: Optional[float]
    randomness_ok: Optional[bool]
    valid: bool
