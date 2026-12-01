"""Encryption: key derivation from the QKD key and AES-GCM message protection."""

from .aes_engine import AESEngine, DecryptionError, EncryptedMessage
from .crypto_utils import (
    b64_decode,
    b64_encode,
    bits_to_bytes,
    bytes_to_bits,
    constant_time_equal,
    ensure_bytes,
    secure_random_bytes,
)
from .key_derivation import (
    KeyDerivationError,
    derive_aes_key,
    derive_key,
    generate_salt,
    hkdf_sha256,
    security_level_bits,
)

__all__ = [
    "AESEngine",
    "DecryptionError",
    "EncryptedMessage",
    "KeyDerivationError",
    "b64_decode",
    "b64_encode",
    "bits_to_bytes",
    "bytes_to_bits",
    "constant_time_equal",
    "derive_aes_key",
    "derive_key",
    "ensure_bytes",
    "generate_salt",
    "hkdf_sha256",
    "secure_random_bytes",
    "security_level_bits",
]
