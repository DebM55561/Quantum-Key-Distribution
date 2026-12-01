"""Validation of the final keys held by Alice and Bob.

Checks that the two keys agree (directly and via a hash comparison, as a real
key-confirmation step would), that they are long enough, and that they pass two
NIST SP 800-22 randomness tests (frequency/monobit and runs).

In a real deployment the hash exchange would use a short authentication tag
over a classical channel; here both keys live in one process, so the direct
comparison is the ground truth and the hash check demonstrates the protocol.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from numpy.typing import ArrayLike

from ..bb84.bases import as_binary_array

# NIST recommends at least 100 bits for these tests.
MIN_RANDOMNESS_LENGTH = 100
DEFAULT_RANDOMNESS_ALPHA = 0.01


def keys_match(alice_key: ArrayLike, bob_key: ArrayLike) -> bool:
    """True if the keys are identical in length and content."""
    a = as_binary_array(alice_key, "alice_key")
    b = as_binary_array(bob_key, "bob_key")
    return a.size == b.size and bool(np.array_equal(a, b))


def key_hash(key: ArrayLike) -> str:
    """SHA-256 hex digest of a bit string (length-prefixed, so ``0`` and ``00`` differ)."""
    bits = as_binary_array(key, "key")
    payload = int(bits.size).to_bytes(8, "big") + np.packbits(bits).tobytes()
    return hashlib.sha256(payload).hexdigest()


def confirm_keys(alice_key: ArrayLike, bob_key: ArrayLike) -> bool:
    """Key confirmation by comparing hash digests instead of the keys themselves."""
    return key_hash(alice_key) == key_hash(bob_key)


def monobit_p_value(key: ArrayLike) -> float:
    """NIST frequency (monobit) test: are ones and zeros about equally frequent?"""
    bits = as_binary_array(key, "key")
    if bits.size == 0:
        raise ValueError("key must not be empty")
    s = int(np.sum(2 * bits.astype(np.int64) - 1))
    s_obs = abs(s) / math.sqrt(bits.size)
    return math.erfc(s_obs / math.sqrt(2.0))


def runs_p_value(key: ArrayLike) -> float:
    """NIST runs test: is the number of 0/1 runs consistent with a random sequence?"""
    bits = as_binary_array(key, "key")
    n = bits.size
    if n == 0:
        raise ValueError("key must not be empty")
    pi = float(bits.mean())
    if abs(pi - 0.5) >= 2.0 / math.sqrt(n):  # frequency pre-test failed
        return 0.0
    v_obs = 1 + int(np.count_nonzero(bits[1:] != bits[:-1]))
    denom = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    return math.erfc(abs(v_obs - 2.0 * n * pi * (1.0 - pi)) / denom)


@dataclass(frozen=True)
class KeyValidationReport:
    """Result of ``validate_keys``.

    ``monobit_p_value``, ``runs_p_value`` and ``randomness_ok`` are None when the
    key is shorter than ``MIN_RANDOMNESS_LENGTH`` (the tests are not meaningful).
    ``num_mismatches`` is None when the keys have different lengths.
    """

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

    @property
    def valid(self) -> bool:
        """Keys agree, are long enough, and show no sign of non-randomness."""
        return (
            self.length_ok
            and self.keys_match
            and self.hash_match
            and self.randomness_ok is not False
        )

    def to_dict(self) -> Dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["valid"] = self.valid
        return d


def validate_keys(
    alice_key: ArrayLike,
    bob_key: ArrayLike,
    min_length: int = 1,
    randomness_alpha: float = DEFAULT_RANDOMNESS_ALPHA,
) -> KeyValidationReport:
    """Validate a pair of final keys.

    Args:
        alice_key / bob_key: the final bit strings.
        min_length: shortest acceptable key (an empty key is never valid).
        randomness_alpha: significance level; a test fails when its p-value is
            below this.
    """
    if min_length < 1:
        raise ValueError("min_length must be at least 1")
    if not 0.0 < randomness_alpha < 1.0:
        raise ValueError("randomness_alpha must be strictly between 0 and 1")

    a = as_binary_array(alice_key, "alice_key")
    b = as_binary_array(bob_key, "bob_key")
    same_length = a.size == b.size
    mismatches = int(np.count_nonzero(a != b)) if same_length else None

    mono = runs = ok = None
    if a.size >= MIN_RANDOMNESS_LENGTH:
        mono, runs = monobit_p_value(a), runs_p_value(a)
        ok = mono >= randomness_alpha and runs >= randomness_alpha

    return KeyValidationReport(
        alice_length=int(a.size),
        bob_length=int(b.size),
        min_length=int(min_length),
        length_ok=a.size >= min_length and b.size >= min_length,
        keys_match=same_length and mismatches == 0,
        num_mismatches=mismatches,
        hash_match=confirm_keys(a, b),
        monobit_p_value=mono,
        runs_p_value=runs,
        randomness_ok=ok,
    )
