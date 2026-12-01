"""Key manager: turns a BB84 run into a final secret key.

Pipeline for each ``BB84Result``:

1. **Security analysis** of the disclosed sample. Abort if the channel looks
   compromised or the sample is too small to tell.
2. **Error correction** (Cascade) on the remaining key.
3. **Verification** with a short hash tag; a mismatch means reconciliation failed.
4. **Privacy amplification** (Toeplitz hashing) down to the length the QBER bound
   and the total leakage allow.

Successful keys are kept in an in-memory ``KeyStore`` under a random id so that
later stages (encryption, the API) can refer to them without passing key bits
around.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from ..bb84.bases import RngLike, ensure_rng
from ..bb84.protocol import BB84Result
from ..security.security_analyzer import SecurityAnalyzer, SecurityReport, SecurityStatus
from .error_correction import CascadeErrorCorrector, ErrorCorrectionResult, verify_keys
from .privacy_amplification import DEFAULT_EPSILON, PrivacyAmplifier, final_key_length, toeplitz_hash


class KeyStatus(str, Enum):
    SUCCESS = "success"
    INSECURE_CHANNEL = "insecure_channel"  # QBER above the abort threshold
    INSUFFICIENT_SAMPLE = "insufficient_sample"  # sample empty or too small to decide
    RECONCILIATION_FAILED = "reconciliation_failed"  # keys still differ after Cascade
    NO_SECRET_KEY = "no_secret_key"  # nothing left after subtracting leakage


def _bits_to_str(bits: NDArray[np.uint8]) -> str:
    return "".join("1" if b else "0" for b in bits)


@dataclass(frozen=True, eq=False)
class KeyResult:
    """Everything produced by one run of the key pipeline.

    ``alice_key`` and ``bob_key`` are identical on success and empty otherwise.
    ``leaked_bits`` is the total disclosed during reconciliation and verification.
    """

    status: KeyStatus
    reasons: Tuple[str, ...]
    num_qubits: int
    raw_key_length: int
    security: Optional[SecurityReport]
    reconciliation: Optional[ErrorCorrectionResult]
    verification_passed: Optional[bool]
    leaked_bits: int
    alice_key: NDArray[np.uint8]
    bob_key: NDArray[np.uint8]
    seed: Optional[NDArray[np.uint8]] = None
    key_id: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.status is KeyStatus.SUCCESS

    @property
    def final_length(self) -> int:
        return int(self.alice_key.size)

    @property
    def key(self) -> NDArray[np.uint8]:
        """The shared secret key (Alice's copy; Bob's is identical)."""
        return self.alice_key

    @property
    def secret_key_rate(self) -> float:
        """Final key bits per transmitted qubit."""
        return self.final_length / self.num_qubits if self.num_qubits else 0.0

    def to_dict(self, include_key: bool = False) -> Dict[str, Any]:
        """JSON-friendly summary. Key material is left out unless ``include_key``."""
        rec = self.reconciliation
        d: Dict[str, Any] = {
            "status": self.status.value,
            "success": self.success,
            "reasons": list(self.reasons),
            "key_id": self.key_id,
            "num_qubits": self.num_qubits,
            "raw_key_length": self.raw_key_length,
            "final_key_length": self.final_length,
            "secret_key_rate": self.secret_key_rate,
            "leaked_bits": self.leaked_bits,
            "verification_passed": self.verification_passed,
            "security": self.security.to_dict() if self.security is not None else None,
            "reconciliation": None
            if rec is None
            else {
                "leaked_bits": rec.leaked_bits,
                "bit_flips": rec.bit_flips,
                "initial_errors": rec.initial_errors,
                "residual_errors": rec.residual_errors,
                "passes": rec.passes,
                "block_sizes": list(rec.block_sizes),
                "efficiency": rec.reconciliation_efficiency,
            },
            "seed": None if self.seed is None else _bits_to_str(self.seed),
        }
        if include_key:
            d["key"] = _bits_to_str(self.alice_key)
        return d


class KeyStore:
    """Thread-safe in-memory store of successful ``KeyResult`` objects by id."""

    def __init__(self) -> None:
        self._keys: Dict[str, KeyResult] = {}
        self._lock = threading.Lock()

    def put(self, result: KeyResult) -> None:
        if result.key_id is None:
            raise ValueError("only results with a key_id can be stored")
        with self._lock:
            self._keys[result.key_id] = result

    def get(self, key_id: str) -> KeyResult:
        with self._lock:
            try:
                return self._keys[key_id]
            except KeyError:
                raise KeyError(f"no key with id {key_id!r}") from None

    def remove(self, key_id: str) -> None:
        with self._lock:
            self._keys.pop(key_id, None)

    def ids(self) -> List[str]:
        with self._lock:
            return list(self._keys)

    def __contains__(self, key_id: object) -> bool:
        with self._lock:
            return key_id in self._keys

    def __len__(self) -> int:
        with self._lock:
            return len(self._keys)


class KeyManager:
    """Runs the post-processing pipeline and stores the resulting keys.

    Args:
        analyzer: security analyzer (default: 11% abort threshold, 99% confidence).
        corrector: error corrector (default: 4-pass Cascade).
        amplifier: privacy amplifier.
        store: where successful keys go (a new ``KeyStore`` by default).
        epsilon: security parameter for the final key length.
        verification_bits: length of the confirmation tag (counted as leakage).
        min_final_key_length: shorter keys are rejected as ``NO_SECRET_KEY``.
        rng: seed or ``Generator`` used for components not supplied explicitly.
    """

    def __init__(
        self,
        analyzer: Optional[SecurityAnalyzer] = None,
        corrector: Optional[CascadeErrorCorrector] = None,
        amplifier: Optional[PrivacyAmplifier] = None,
        store: Optional[KeyStore] = None,
        epsilon: float = DEFAULT_EPSILON,
        verification_bits: int = 64,
        min_final_key_length: int = 1,
        rng: RngLike = None,
    ) -> None:
        if not 0.0 < epsilon < 1.0:
            raise ValueError("epsilon must be strictly between 0 and 1")
        if min_final_key_length < 1:
            raise ValueError("min_final_key_length must be at least 1")
        if not 4 <= verification_bits <= 256 or verification_bits % 4:
            raise ValueError("verification_bits must be a multiple of 4 between 4 and 256")

        cascade_rng, amplify_rng = ensure_rng(rng).spawn(2)
        self.analyzer = analyzer if analyzer is not None else SecurityAnalyzer()
        self.corrector = corrector if corrector is not None else CascadeErrorCorrector(rng=cascade_rng)
        self.amplifier = amplifier if amplifier is not None else PrivacyAmplifier(rng=amplify_rng)
        self.store = store if store is not None else KeyStore()
        self.epsilon = float(epsilon)
        self.verification_bits = int(verification_bits)
        self.min_final_key_length = int(min_final_key_length)

    def process(self, result: BB84Result) -> KeyResult:
        """Distill a secret key from ``result``, or report why that is not possible."""
        empty = np.zeros(0, dtype=np.uint8)
        raw_len = result.key_length

        def fail(status, reason, **kw) -> KeyResult:
            return KeyResult(
                status=status,
                reasons=(reason,),
                num_qubits=result.num_qubits,
                raw_key_length=raw_len,
                security=kw.get("security"),
                reconciliation=kw.get("reconciliation"),
                verification_passed=kw.get("verification_passed"),
                leaked_bits=kw.get("leaked_bits", 0),
                alice_key=empty,
                bob_key=empty,
            )

        # 1. security analysis
        try:
            report = self.analyzer.analyze(result)
        except ValueError:
            return fail(KeyStatus.INSUFFICIENT_SAMPLE, "no sample bits were disclosed, so the QBER cannot be estimated")
        if report.status is SecurityStatus.INSECURE:
            return fail(KeyStatus.INSECURE_CHANNEL, "; ".join(report.reasons), security=report)
        if report.status is SecurityStatus.INCONCLUSIVE:
            return fail(KeyStatus.INSUFFICIENT_SAMPLE, "; ".join(report.reasons), security=report)
        if raw_len == 0:
            return fail(KeyStatus.NO_SECRET_KEY, "no sifted key bits remain after sampling", security=report)

        # 2. error correction
        ec = self.corrector.correct(result.alice_key, result.bob_key, report.estimate.qber)

        # 3. verification (the tag is public, so it counts as leakage)
        leaked = ec.leaked_bits + self.verification_bits
        if not verify_keys(result.alice_key, ec.corrected_key, self.verification_bits):
            return fail(
                KeyStatus.RECONCILIATION_FAILED,
                f"keys still differ after error correction ({ec.residual_errors} residual errors)",
                security=report,
                reconciliation=ec,
                verification_passed=False,
                leaked_bits=leaked,
            )

        # 4. privacy amplification
        length = final_key_length(raw_len, report.estimate.upper_bound, leaked, self.epsilon)
        if length < self.min_final_key_length:
            return fail(
                KeyStatus.NO_SECRET_KEY,
                f"{raw_len} reconciled bits minus leakage ({leaked}) and the QBER bound "
                f"leave no secret key (need at least {self.min_final_key_length} bits)",
                security=report,
                reconciliation=ec,
                verification_passed=True,
                leaked_bits=leaked,
            )
        amplified = self.amplifier.amplify(result.alice_key, length)
        bob_final = toeplitz_hash(ec.corrected_key, amplified.seed, length)

        key_id = uuid.uuid4().hex
        reasons = (
            f"distilled {length} secret bits from {raw_len} sifted bits "
            f"(leaked {leaked}, QBER upper bound {report.estimate.upper_bound:.2%})",
        )
        key_result = KeyResult(
            status=KeyStatus.SUCCESS,
            reasons=reasons,
            num_qubits=result.num_qubits,
            raw_key_length=raw_len,
            security=report,
            reconciliation=ec,
            verification_passed=True,
            leaked_bits=leaked,
            alice_key=amplified.final_key,
            bob_key=bob_final,
            seed=amplified.seed,
            key_id=key_id,
        )
        self.store.put(key_result)
        return key_result

    def get_key(self, key_id: str) -> KeyResult:
        """Look up a stored key (raises ``KeyError`` if unknown)."""
        return self.store.get(key_id)
