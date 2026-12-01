"""Security analysis: QBER estimation, the abort decision and key validation."""

from .key_validation import (
    KeyValidationReport,
    confirm_keys,
    key_hash,
    keys_match,
    monobit_p_value,
    runs_p_value,
    validate_keys,
)
from .qber import (
    QberEstimate,
    binary_entropy,
    compute_qber,
    count_errors,
    estimate_from_result,
    estimate_qber,
    hoeffding_margin,
    wilson_interval,
)
from .security_analyzer import (
    QBER_ABORT_THRESHOLD,
    SecurityAnalyzer,
    SecurityReport,
    SecurityStatus,
    secret_key_fraction,
)

__all__ = [
    "QBER_ABORT_THRESHOLD",
    "KeyValidationReport",
    "QberEstimate",
    "SecurityAnalyzer",
    "SecurityReport",
    "SecurityStatus",
    "binary_entropy",
    "compute_qber",
    "confirm_keys",
    "count_errors",
    "estimate_from_result",
    "estimate_qber",
    "hoeffding_margin",
    "key_hash",
    "keys_match",
    "monobit_p_value",
    "runs_p_value",
    "secret_key_fraction",
    "validate_keys",
    "wilson_interval",
]
