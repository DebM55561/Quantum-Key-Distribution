"""Privacy amplification with Toeplitz universal hashing.

Reconciled keys are identical but partly known to Eve: through the errors she
caused, through the parities announced during error correction, and through the
confirmation tag. Hashing the key down to a shorter string with a randomly
chosen universal hash function leaves her with negligible information about the
result (leftover hash lemma).

The hash is multiplication by a random binary Toeplitz matrix ``T`` of shape
``(output_length, n)``. It is fixed by ``n + output_length - 1`` random seed
bits (one per diagonal) that Alice picks and announces publicly. Computing
``T @ x`` over GF(2) is a convolution, so it is done with an FFT instead of
building the matrix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..bb84.bases import RngLike, as_binary_array, ensure_rng, random_bits
from ..security.qber import binary_entropy

DEFAULT_EPSILON = 1e-9


def final_key_length(
    n: int,
    qber_upper_bound: float,
    leaked_bits: int,
    epsilon: float = DEFAULT_EPSILON,
) -> int:
    """Length of the secret key that can be distilled from ``n`` reconciled bits.

    ``floor(n * (1 - h(e)) - leaked_bits - 2 * log2(1 / epsilon))``, never below 0.

    * ``n * h(e)`` bounds what Eve can know from the disturbance, using the
      upper confidence bound ``e`` on the QBER (so sampling fluctuations are
      covered); in BB84 the phase error rate equals the bit error rate.
    * ``leaked_bits`` is everything disclosed during reconciliation and
      verification.
    * ``2 * log2(1 / epsilon)`` is the security margin: the final key is within
      about ``epsilon`` of perfectly secret.

    This is the standard simplified formula, not a fully composable finite-key
    bound; treat it as a sound engineering estimate for a simulator.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if leaked_bits < 0:
        raise ValueError("leaked_bits must be non-negative")
    if not 0.0 <= qber_upper_bound <= 1.0:
        raise ValueError("qber_upper_bound must be in [0, 1]")
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must be strictly between 0 and 1")
    if qber_upper_bound >= 0.5:
        return 0
    length = n * (1.0 - binary_entropy(qber_upper_bound)) - leaked_bits - 2.0 * math.log2(1.0 / epsilon)
    return max(0, math.floor(length))


def toeplitz_seed_length(n: int, output_length: int) -> int:
    """Number of seed bits that define an ``output_length`` x ``n`` Toeplitz matrix."""
    if n < 0 or output_length < 0:
        raise ValueError("lengths must be non-negative")
    return max(0, n + output_length - 1)


def generate_seed(n: int, output_length: int, rng: RngLike = None) -> NDArray[np.uint8]:
    """Random Toeplitz seed for hashing ``n`` bits down to ``output_length``."""
    return random_bits(toeplitz_seed_length(n, output_length), rng)


def toeplitz_hash(key: ArrayLike, seed: ArrayLike, output_length: int) -> NDArray[np.uint8]:
    """Multiply ``key`` by the Toeplitz matrix defined by ``seed``, over GF(2).

    The matrix entry in row ``i``, column ``j`` is ``seed[i - j + n - 1]``.

    Raises:
        ValueError: if ``output_length`` exceeds the key length or the seed has
            the wrong length.
    """
    x = as_binary_array(key, "key")
    s = as_binary_array(seed, "seed")
    n, ell = int(x.size), int(output_length)
    if ell < 0:
        raise ValueError("output_length must be non-negative")
    if ell > n:
        raise ValueError(f"output_length ({ell}) cannot exceed the key length ({n})")
    if s.size != toeplitz_seed_length(n, ell):
        raise ValueError(f"seed must have {toeplitz_seed_length(n, ell)} bits, got {s.size}")
    if ell == 0:
        return np.zeros(0, dtype=np.uint8)

    # y_i = sum_j seed[i + n - 1 - j] * x_j  is entry (i + n - 1) of the convolution seed * x
    size = 1 << int(s.size + n - 2).bit_length()
    conv = np.fft.irfft(np.fft.rfft(s, size) * np.fft.rfft(x, size), size)
    return (np.rint(conv[n - 1 : n - 1 + ell]).astype(np.int64) & 1).astype(np.uint8)


@dataclass(frozen=True, eq=False)
class AmplificationResult:
    """A distilled key together with the public seed that produced it."""

    final_key: NDArray[np.uint8]
    seed: NDArray[np.uint8]
    input_length: int

    @property
    def output_length(self) -> int:
        return int(self.final_key.size)

    @property
    def compression_ratio(self) -> float:
        return self.output_length / self.input_length if self.input_length else 0.0


class PrivacyAmplifier:
    """Alice's side of privacy amplification: pick a seed, hash the key.

    Bob applies the same public seed to his (identical) reconciled key with
    ``toeplitz_hash``.
    """

    def __init__(self, rng: RngLike = None) -> None:
        self._rng = ensure_rng(rng)

    def amplify(
        self,
        key: ArrayLike,
        output_length: int,
        seed: ArrayLike = None,
    ) -> AmplificationResult:
        """Hash ``key`` down to ``output_length`` bits.

        A fresh random seed is drawn unless one is supplied.
        """
        x = as_binary_array(key, "key")
        if seed is None:
            seed_arr = generate_seed(x.size, output_length, self._rng)
        else:
            seed_arr = as_binary_array(seed, "seed")
        out = toeplitz_hash(x, seed_arr, output_length)
        return AmplificationResult(out, seed_arr.copy(), int(x.size))
