"""Turns a QBER estimate into a security decision.

Decision rule (``abort_threshold`` defaults to 11%, the asymptotic BB84 limit
where ``1 - 2 h(e)`` reaches zero):

* **SECURE**: the one-sided upper confidence bound on QBER is at or below the
  threshold, so a key can be distilled.
* **INSECURE**: the observed QBER itself exceeds the threshold. Abort.
* **INCONCLUSIVE**: the observed QBER is below the threshold but the sample is
  too small to rule out a true QBER above it. Disclose a larger sample.

Separately the analyzer flags **suspected eavesdropping** when the QBER is
significantly above the noise the channel is expected to produce. That can
happen well below the abort threshold: a partial intercept-resend attack with
interception probability ``p`` adds ``p / 4`` to the QBER.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, Tuple

from numpy.typing import ArrayLike

from .qber import DEFAULT_CONFIDENCE, QberEstimate, binary_entropy, estimate_qber

if TYPE_CHECKING:
    from ..bb84.protocol import BB84Result

QBER_ABORT_THRESHOLD = 0.11


def secret_key_fraction(qber: float) -> float:
    """Asymptotic secret fraction of the sifted key, ``max(0, 1 - 2 h(qber))``.

    The Shor-Preskill bound for BB84 with one-way post-processing and ideal
    error correction. It ignores finite-size effects, so treat it as an upper
    limit on what privacy amplification can keep. Any QBER of 50% or more
    leaves nothing (``h`` is symmetric about 0.5, so the formula alone would
    wrongly turn positive again above it).
    """
    if not 0.0 <= qber <= 1.0:
        raise ValueError(f"qber must be in [0, 1], got {qber}")
    if qber >= 0.5:
        return 0.0
    return max(0.0, 1.0 - 2.0 * binary_entropy(qber))


class SecurityStatus(str, Enum):
    SECURE = "secure"
    INCONCLUSIVE = "inconclusive"
    INSECURE = "insecure"


@dataclass(frozen=True)
class SecurityReport:
    """Outcome of a security analysis.

    Attributes:
        status: the decision (see module docstring).
        estimate: the underlying QBER estimate.
        abort_threshold: QBER above which the key is rejected.
        expected_noise_qber: QBER the channel is expected to produce without Eve.
        excess_qber: observed QBER minus the expected noise (may be negative).
        eavesdropping_suspected: True when the lower confidence bound on QBER is
            above the expected noise.
        estimated_interception_fraction: if the excess is due to intercept-resend,
            the fraction of qubits Eve attacked (0 to 1). Assumes the attack's
            errors and the channel noise are independent.
        secret_key_fraction: asymptotic secret fraction at the observed QBER.
        conservative_secret_key_fraction: the same at the upper confidence bound.
        reasons: human-readable explanation of the decision.
    """

    status: SecurityStatus
    estimate: QberEstimate
    abort_threshold: float
    expected_noise_qber: float
    excess_qber: float
    eavesdropping_suspected: bool
    estimated_interception_fraction: float
    secret_key_fraction: float
    conservative_secret_key_fraction: float
    reasons: Tuple[str, ...]

    @property
    def secure(self) -> bool:
        return self.status is SecurityStatus.SECURE

    @property
    def should_abort(self) -> bool:
        return self.status is SecurityStatus.INSECURE

    def to_dict(self) -> Dict[str, Any]:
        """Plain-value form, JSON-serializable (for the API layer)."""
        e = self.estimate
        return {
            "status": self.status.value,
            "secure": self.secure,
            "should_abort": self.should_abort,
            "qber": e.qber,
            "sample_size": e.sample_size,
            "num_errors": e.num_errors,
            "confidence": e.confidence,
            "ci_low": e.ci_low,
            "ci_high": e.ci_high,
            "upper_bound": e.upper_bound,
            "abort_threshold": self.abort_threshold,
            "expected_noise_qber": self.expected_noise_qber,
            "excess_qber": self.excess_qber,
            "eavesdropping_suspected": self.eavesdropping_suspected,
            "estimated_interception_fraction": self.estimated_interception_fraction,
            "secret_key_fraction": self.secret_key_fraction,
            "conservative_secret_key_fraction": self.conservative_secret_key_fraction,
            "reasons": list(self.reasons),
        }


class SecurityAnalyzer:
    """Evaluates the disclosed sample of a BB84 run.

    Args:
        abort_threshold: reject the key when QBER exceeds this (default 11%).
        confidence: confidence level for the bounds (default 99%).
        expected_noise_qber: QBER the honest channel should produce, e.g.
            ``channel.noise.expected_qber``. Used to spot eavesdropping below
            the abort threshold.
    """

    def __init__(
        self,
        abort_threshold: float = QBER_ABORT_THRESHOLD,
        confidence: float = DEFAULT_CONFIDENCE,
        expected_noise_qber: float = 0.0,
    ) -> None:
        if not 0.0 < abort_threshold < 0.5:
            raise ValueError(f"abort_threshold must be in (0, 0.5), got {abort_threshold}")
        if not 0.0 < confidence < 1.0:
            raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")
        if not 0.0 <= expected_noise_qber < 0.5:
            raise ValueError(f"expected_noise_qber must be in [0, 0.5), got {expected_noise_qber}")
        self.abort_threshold = float(abort_threshold)
        self.confidence = float(confidence)
        self.expected_noise_qber = float(expected_noise_qber)

    def analyze(self, result: "BB84Result") -> SecurityReport:
        """Analyze the sample disclosed in a protocol result."""
        return self.analyze_sample(result.alice_sample_bits, result.bob_sample_bits)

    def analyze_sample(self, alice_sample: ArrayLike, bob_sample: ArrayLike) -> SecurityReport:
        """Analyze two copies of a disclosed sample.

        Raises:
            ValueError: if the sample is empty (nothing to estimate from).
        """
        est = estimate_qber(alice_sample, bob_sample, self.confidence)
        baseline = self.expected_noise_qber
        threshold = self.abort_threshold

        excess = est.qber - baseline
        suspected = est.ci_low > baseline
        # Independent errors combine as e = a + b - 2ab, so Eve's own error
        # contribution a = (e - b) / (1 - 2b); intercept-resend gives a = p / 4.
        eve_error = max(0.0, excess) / (1.0 - 2.0 * baseline)
        fraction = min(1.0, 4.0 * eve_error)

        reasons = []
        if est.upper_bound <= threshold:
            status = SecurityStatus.SECURE
            reasons.append(
                f"QBER {est.qber:.2%} with upper bound {est.upper_bound:.2%} "
                f"is within the {threshold:.0%} limit"
            )
        elif est.qber > threshold:
            status = SecurityStatus.INSECURE
            reasons.append(f"QBER {est.qber:.2%} exceeds the {threshold:.0%} abort threshold")
        else:
            status = SecurityStatus.INCONCLUSIVE
            reasons.append(
                f"QBER {est.qber:.2%} is below the {threshold:.0%} limit, but the upper bound "
                f"{est.upper_bound:.2%} is not; the sample of {est.sample_size} bits is too small"
            )

        if suspected:
            reasons.append(
                f"QBER is significantly above the expected channel noise of {baseline:.2%}; "
                f"eavesdropping suspected (about {fraction:.0%} of qubits if intercept-resend)"
            )

        return SecurityReport(
            status=status,
            estimate=est,
            abort_threshold=threshold,
            expected_noise_qber=baseline,
            excess_qber=excess,
            eavesdropping_suspected=suspected,
            estimated_interception_fraction=fraction,
            secret_key_fraction=secret_key_fraction(est.qber),
            conservative_secret_key_fraction=secret_key_fraction(est.upper_bound),
            reasons=tuple(reasons),
        )
