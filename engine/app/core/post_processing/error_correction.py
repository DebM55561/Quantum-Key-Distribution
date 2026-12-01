"""Information reconciliation with the Cascade protocol.

After sifting, Alice's and Bob's keys still differ in a few positions. Cascade
makes Bob's key equal Alice's using only public parity comparisons:

1. Split the key into blocks and compare block parities. Alice announces one
   parity bit per block.
2. In each block whose parity disagrees there is an odd number of errors. A
   binary search (one parity bit per step) pinpoints one and Bob flips it.
3. Repeat with a fresh random permutation and doubled block size. Whenever a
   bit is flipped, the blocks of earlier passes that contain it are re-checked
   against the parities Alice already announced (free) and fixed the same way.
   This back-tracking is the "cascade".

Every parity bit Alice reveals is information Eve can use, so ``leaked_bits``
counts them all; privacy amplification later removes that much from the key.

This is an in-process simulation of the two-party exchange: Alice's key is read
only to produce the parities that would cross the public channel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..bb84.bases import RngLike, as_binary_array, ensure_rng
from ..security.key_validation import key_hash
from ..security.qber import binary_entropy

# First-pass block size is about 0.73 / QBER (Brassard & Salvail, 1993).
CASCADE_BLOCK_CONSTANT = 0.73
# A sample QBER of zero says nothing about the rest of the key, so size the
# first-pass blocks as if the QBER were at least this.
DEFAULT_QBER_FLOOR = 0.005


def verify_keys(alice_key: ArrayLike, bob_key: ArrayLike, tag_bits: int = 64) -> bool:
    """Key confirmation: compare a ``tag_bits``-long hash tag of each key.

    Disclosing the tag leaks ``tag_bits`` bits, which callers must account for.
    A wrong key passes with probability about ``2 ** -tag_bits``.
    """
    if not 4 <= tag_bits <= 256 or tag_bits % 4:
        raise ValueError("tag_bits must be a multiple of 4 between 4 and 256")
    hex_chars = tag_bits // 4
    return key_hash(alice_key)[:hex_chars] == key_hash(bob_key)[:hex_chars]


@dataclass(frozen=True, eq=False)
class ErrorCorrectionResult:
    """Outcome of one Cascade run.

    Attributes:
        corrected_key: Bob's key after correction.
        leaked_bits: parity bits disclosed over the public channel.
        bit_flips: how many bits Bob flipped (a flip on a correct bit can happen
            when a block held an even number of errors and is later undone).
        initial_errors / residual_errors: differences between the keys before and
            after. Only a simulation can know these; a real Bob would not.
        block_sizes: block size used in each pass.
    """

    corrected_key: NDArray[np.uint8]
    leaked_bits: int
    bit_flips: int
    initial_errors: int
    residual_errors: int
    block_sizes: Tuple[int, ...]

    @property
    def key_length(self) -> int:
        return int(self.corrected_key.size)

    @property
    def passes(self) -> int:
        return len(self.block_sizes)

    @property
    def success(self) -> bool:
        """True if the keys now agree completely (ground truth from the simulation)."""
        return self.residual_errors == 0

    @property
    def reconciliation_efficiency(self) -> Optional[float]:
        """Leakage divided by the Shannon minimum ``n * h(e)``; 1.0 is perfect.

        Cascade typically reaches about 1.1 to 1.3. None when the keys had no
        errors (the minimum is zero).
        """
        if self.initial_errors == 0:
            return None
        minimum = self.key_length * binary_entropy(self.initial_errors / self.key_length)
        return self.leaked_bits / minimum if minimum > 0 else None


class CascadeErrorCorrector:
    """Cascade reconciliation.

    Args:
        passes: number of passes (the original protocol uses 4).
        initial_block_size: first-pass block size; derived from the QBER
            (``0.73 / qber``) when omitted. Later passes double it.
        qber_floor: lower limit applied to the QBER when deriving the block size.
        rng: seed or ``Generator`` for the per-pass permutations.
    """

    def __init__(
        self,
        passes: int = 4,
        initial_block_size: Optional[int] = None,
        qber_floor: float = DEFAULT_QBER_FLOOR,
        rng: RngLike = None,
    ) -> None:
        if passes < 1:
            raise ValueError("passes must be at least 1")
        if initial_block_size is not None and initial_block_size < 1:
            raise ValueError("initial_block_size must be at least 1")
        if not 0.0 < qber_floor <= 0.5:
            raise ValueError("qber_floor must be in (0, 0.5]")
        self.passes = int(passes)
        self.initial_block_size = initial_block_size
        self.qber_floor = float(qber_floor)
        self._rng = ensure_rng(rng)

    def first_block_size(self, n: int, qber: float) -> int:
        """Block size for pass one on an ``n``-bit key at the given QBER."""
        if self.initial_block_size is not None:
            return max(1, min(n, int(self.initial_block_size)))
        k = math.ceil(CASCADE_BLOCK_CONSTANT / max(qber, self.qber_floor))
        return max(1, min(n, max(2, k)))

    def correct(self, alice_key: ArrayLike, bob_key: ArrayLike, qber: float) -> ErrorCorrectionResult:
        """Correct Bob's key to match Alice's.

        Args:
            alice_key / bob_key: equal-length keys; neither input is modified.
            qber: estimated error rate, used only to size the blocks.
        """
        if not 0.0 <= qber <= 1.0:
            raise ValueError(f"qber must be in [0, 1], got {qber}")
        a = as_binary_array(alice_key, "alice_key")
        b = as_binary_array(bob_key, "bob_key").copy()
        if a.size != b.size:
            raise ValueError(f"keys must have equal length ({a.size} != {b.size})")
        n = int(a.size)
        initial_errors = int(np.count_nonzero(a != b))
        if n == 0:
            return ErrorCorrectionResult(b, 0, 0, 0, 0, ())

        k1 = self.first_block_size(n, qber)
        perms: List[NDArray[np.intp]] = []
        inverses: List[NDArray[np.intp]] = []
        sizes: List[int] = []
        alice_parities: List[NDArray[np.int64]] = []  # what Alice announced, per pass and block
        leaked = 0
        flips = 0
        max_flips = 10 * n + 100  # safety valve; never reached in practice

        def block(p: int, blk: int) -> NDArray[np.intp]:
            start = blk * sizes[p]
            return perms[p][start : start + sizes[p]]

        def mismatched(p: int, blk: int) -> bool:
            return (int(b[block(p, blk)].sum()) & 1) != alice_parities[p][blk]

        def binary_search(idx: NDArray[np.intp]) -> int:
            """Find one erroneous position in a block with odd parity mismatch."""
            nonlocal leaked
            lo, hi = 0, idx.size
            while hi - lo > 1:
                mid = (lo + hi) // 2
                left = idx[lo:mid]
                leaked += 1  # Alice reveals the parity of the left half
                if (int(a[left].sum()) ^ int(b[left].sum())) & 1:
                    hi = mid
                else:
                    lo = mid
            return int(idx[lo])

        def repair(p: int, blk: int) -> None:
            """Fix block (p, blk) and cascade through every other pass."""
            nonlocal flips
            stack = [(p, blk)]
            while stack and flips <= max_flips:
                pp, bb = stack.pop()
                if not mismatched(pp, bb):
                    continue
                pos = binary_search(block(pp, bb))
                b[pos] ^= 1
                flips += 1
                for q in range(len(perms)):
                    if q != pp:
                        stack.append((q, int(inverses[q][pos]) // sizes[q]))

        for p in range(self.passes):
            k = min(n, k1 * (2**p))
            perm = np.arange(n, dtype=np.intp) if p == 0 else self._rng.permutation(n).astype(np.intp)
            inverse = np.empty(n, dtype=np.intp)
            inverse[perm] = np.arange(n, dtype=np.intp)
            perms.append(perm)
            inverses.append(inverse)
            sizes.append(k)

            starts = np.arange(0, n, k)
            alice_parities.append(np.add.reduceat(a[perm].astype(np.int64), starts) & 1)
            leaked += starts.size  # Alice announces one parity per block

            for blk in range(starts.size):
                repair(p, blk)

        residual = int(np.count_nonzero(a != b))
        return ErrorCorrectionResult(
            corrected_key=b,
            leaked_bits=leaked,
            bit_flips=flips,
            initial_errors=initial_errors,
            residual_errors=residual,
            block_sizes=tuple(sizes),
        )
