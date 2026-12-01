"""Quantum bit error rate (QBER) estimation.

After sifting, Alice and Bob publicly compare a random sample of their sifted
bits. The fraction that disagree estimates the QBER of the *remaining* key,
because the sample was chosen uniformly at random.

Two statements are attached to each estimate:

* a two-sided **Wilson score interval** at the requested confidence, for
  reporting how precisely the QBER is known;
* a one-sided **Hoeffding upper bound** that holds with probability at least
  ``confidence``. It is looser than Wilson but needs no approximation, so it is
  the number the security decision relies on. (Hoeffding's inequality also
  holds when sampling without replacement, as here.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import TYPE_CHECKING, Union

import numpy as np
from numpy.typing import ArrayLike

from ..bb84.bases import as_binary_array

if TYPE_CHECKING:  # avoid a runtime import cycle risk; only needed for typing
    from ..bb84.protocol import BB84Result

DEFAULT_CONFIDENCE = 0.99


def binary_entropy(p: Union[float, ArrayLike]):
    """Binary (Shannon) entropy ``h(p) = -p log2 p - (1-p) log2 (1-p)``, with ``h(0) = h(1) = 0``."""
    arr = np.asarray(p, dtype=float)
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("probabilities must be in [0, 1]")
    safe = np.clip(arr, 1e-300, 1.0 - 1e-16)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(safe * np.log2(safe) + (1.0 - safe) * np.log2(1.0 - safe))
    h = np.where((arr == 0.0) | (arr == 1.0), 0.0, h)
    return float(h) if h.ndim == 0 else h


def _check_confidence(confidence: float) -> float:
    confidence = float(confidence)
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")
    return confidence


def count_errors(alice_bits: ArrayLike, bob_bits: ArrayLike) -> int:
    """Number of positions where the two bit strings differ."""
    a = as_binary_array(alice_bits, "alice_bits")
    b = as_binary_array(bob_bits, "bob_bits")
    if a.size != b.size:
        raise ValueError(f"bit strings must have equal length ({a.size} != {b.size})")
    return int(np.count_nonzero(a != b))


def compute_qber(alice_bits: ArrayLike, bob_bits: ArrayLike) -> float:
    """Fraction of differing bits. Raises ``ValueError`` for empty input (QBER is undefined)."""
    a = as_binary_array(alice_bits, "alice_bits")
    if a.size == 0:
        raise ValueError("cannot compute QBER of an empty sample")
    return count_errors(a, bob_bits) / a.size


def hoeffding_margin(sample_size: int, confidence: float = DEFAULT_CONFIDENCE) -> float:
    """One-sided Hoeffding margin: with probability >= ``confidence`` the true
    error rate is at most the observed one plus ``sqrt(ln(1/(1-confidence)) / (2n))``."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    eps = 1.0 - _check_confidence(confidence)
    return math.sqrt(math.log(1.0 / eps) / (2.0 * sample_size))


def wilson_interval(num_errors: int, sample_size: int, confidence: float = DEFAULT_CONFIDENCE):
    """Two-sided Wilson score interval ``(low, high)`` for a binomial proportion."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if not 0 <= num_errors <= sample_size:
        raise ValueError("num_errors must be between 0 and sample_size")
    z = NormalDist().inv_cdf(0.5 + _check_confidence(confidence) / 2.0)
    n = sample_size
    p = num_errors / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    # The interval touches 0 (or 1) exactly when there are no errors (or only
    # errors); snap there so rounding noise can't produce a ~1e-18 "lower bound".
    low = 0.0 if num_errors == 0 else max(0.0, center - half)
    high = 1.0 if num_errors == n else min(1.0, center + half)
    return low, high


@dataclass(frozen=True)
class QberEstimate:
    """QBER measured on a disclosed sample, with uncertainty.

    Attributes:
        sample_size / num_errors: what was compared.
        qber: observed error rate ``num_errors / sample_size``.
        confidence: confidence level behind the two bounds below.
        ci_low / ci_high: two-sided Wilson interval.
        upper_bound: one-sided Hoeffding upper bound on the true QBER.
    """

    sample_size: int
    num_errors: int
    qber: float
    confidence: float
    ci_low: float
    ci_high: float
    upper_bound: float

    @property
    def margin(self) -> float:
        """Hoeffding margin added to the observed QBER to get ``upper_bound`` (before clipping at 1)."""
        return hoeffding_margin(self.sample_size, self.confidence)


def estimate_qber(
    alice_sample: ArrayLike,
    bob_sample: ArrayLike,
    confidence: float = DEFAULT_CONFIDENCE,
) -> QberEstimate:
    """Estimate the QBER from the two parties' copies of the disclosed sample."""
    a = as_binary_array(alice_sample, "alice_sample")
    errors = count_errors(a, bob_sample)
    n = int(a.size)
    if n == 0:
        raise ValueError("cannot estimate QBER from an empty sample")
    qber = errors / n
    low, high = wilson_interval(errors, n, confidence)
    upper = min(1.0, qber + hoeffding_margin(n, confidence))
    return QberEstimate(
        sample_size=n,
        num_errors=errors,
        qber=qber,
        confidence=float(confidence),
        ci_low=low,
        ci_high=high,
        upper_bound=upper,
    )


def estimate_from_result(result: "BB84Result", confidence: float = DEFAULT_CONFIDENCE) -> QberEstimate:
    """Estimate the QBER from the sample disclosed in a ``BB84Result``."""
    return estimate_qber(result.alice_sample_bits, result.bob_sample_bits, confidence)
