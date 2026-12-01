"""Deriving symmetric keys from the final QKD key.

The key that comes out of privacy amplification is a long bit string of
arbitrary length. HKDF-SHA256 (RFC 5869) turns it into fixed-size keys that
are safe to hand to AES.

Alice and Bob each hold an identical copy of the QKD key, so they derive the
same AES key independently. Only the (public) salt and context need to agree.
The output can never be stronger than the secret that goes in, so the key
bit length is bound into the derivation and a minimum is enforced.
"""

from __future__ import annotations

from typing import Optional

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from numpy.typing import ArrayLike

from ..bb84.bases import as_binary_array
from .crypto_utils import BytesLike, bits_to_bytes, secure_random_bytes

DEFAULT_KEY_SIZE = 32  # bytes: AES-256
DEFAULT_MIN_KEY_BITS = 128
DEFAULT_SALT_SIZE = 32
MAX_OUTPUT_LENGTH = 255 * 32  # HKDF-SHA256 limit
_LABEL = b"BB84-QKD/HKDF-SHA256/v1"


class KeyDerivationError(ValueError):
    """The QKD key is too short, or a derivation parameter is invalid."""


def generate_salt(size: int = DEFAULT_SALT_SIZE) -> bytes:
    """Random salt. It is public: Alice picks it and sends it to Bob in the clear."""
    if size < 1:
        raise ValueError("salt size must be at least 1 byte")
    return secure_random_bytes(size)


def hkdf_sha256(ikm: BytesLike, length: int, salt: Optional[BytesLike] = None, info: BytesLike = b"") -> bytes:
    """Plain RFC 5869 HKDF-SHA256 (extract-then-expand)."""
    if not 1 <= length <= MAX_OUTPUT_LENGTH:
        raise KeyDerivationError(f"length must be between 1 and {MAX_OUTPUT_LENGTH} bytes, got {length}")
    return HKDF(
        algorithm=hashes.SHA256(),
        length=length,
        salt=None if salt is None else bytes(salt),
        info=bytes(info),
    ).derive(bytes(ikm))


def derive_key(
    key_bits: ArrayLike,
    length: int = DEFAULT_KEY_SIZE,
    salt: Optional[BytesLike] = None,
    context: BytesLike = b"",
    min_key_bits: int = DEFAULT_MIN_KEY_BITS,
) -> bytes:
    """Derive ``length`` bytes of key material from a QKD key.

    Args:
        key_bits: the final secret key (bits), e.g. ``KeyResult.key``.
        length: output size in bytes; 16, 24 or 32 suit AES.
        salt: optional public random salt (see ``generate_salt``).
        context: label that separates uses of the same QKD key. Different
            contexts give unrelated keys, e.g. ``b"alice->bob"``.
        min_key_bits: refuse QKD keys shorter than this.

    Raises:
        KeyDerivationError: if the key is shorter than ``min_key_bits`` or
            ``length`` is out of range.
    """
    bits = as_binary_array(key_bits, "key_bits")
    if min_key_bits < 1:
        raise ValueError("min_key_bits must be at least 1")
    if bits.size < min_key_bits:
        raise KeyDerivationError(
            f"QKD key has {bits.size} bits; at least {min_key_bits} are required to derive a key"
        )
    # Packing pads the last byte with zeros, so bind the exact bit length to
    # keep keys of different lengths from colliding.
    info = _LABEL + int(bits.size).to_bytes(8, "big") + bytes(context)
    return hkdf_sha256(bits_to_bytes(bits), length, salt, info)


def derive_aes_key(
    key_bits: ArrayLike,
    key_size: int = DEFAULT_KEY_SIZE,
    salt: Optional[BytesLike] = None,
    context: BytesLike = b"",
    min_key_bits: int = DEFAULT_MIN_KEY_BITS,
) -> bytes:
    """``derive_key`` restricted to valid AES key sizes (16, 24 or 32 bytes)."""
    if key_size not in (16, 24, 32):
        raise KeyDerivationError("AES key size must be 16, 24 or 32 bytes")
    return derive_key(key_bits, key_size, salt, context, min_key_bits)


def security_level_bits(num_key_bits: int, output_length: int = DEFAULT_KEY_SIZE) -> int:
    """Best-case security of a derived key against brute force, in bits.

    Derivation cannot add entropy, so this is ``min(QKD key bits, 8 * output length)``.
    """
    if num_key_bits < 0 or output_length < 1:
        raise ValueError("invalid lengths")
    return min(int(num_key_bits), 8 * int(output_length))
