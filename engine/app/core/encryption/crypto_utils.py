"""Small helpers shared by the encryption modules."""

from __future__ import annotations

import base64
import binascii
import hmac
import os
from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..bb84.bases import as_binary_array

BytesLike = Union[bytes, bytearray, memoryview]


def bits_to_bytes(bits: ArrayLike) -> bytes:
    """Pack a bit string into bytes, most significant bit first.

    A length that is not a multiple of 8 is padded with zero bits at the end, so
    callers that care about the exact bit length must record it separately.
    """
    arr = as_binary_array(bits, "bits")
    return np.packbits(arr).tobytes()


def bytes_to_bits(data: BytesLike, bit_length: int = None) -> NDArray[np.uint8]:
    """Unpack bytes into a bit array, most significant bit first.

    ``bit_length`` trims trailing padding (it cannot exceed ``8 * len(data)``).
    """
    raw = np.frombuffer(bytes(data), dtype=np.uint8)
    bits = np.unpackbits(raw)
    if bit_length is None:
        return bits
    if not 0 <= bit_length <= bits.size:
        raise ValueError(f"bit_length must be between 0 and {bits.size}, got {bit_length}")
    return bits[:bit_length]


def ensure_bytes(data: Union[BytesLike, str], encoding: str = "utf-8") -> bytes:
    """Return ``data`` as ``bytes``, encoding strings."""
    if isinstance(data, str):
        return data.encode(encoding)
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    raise TypeError(f"expected bytes or str, got {type(data).__name__}")


def secure_random_bytes(n: int) -> bytes:
    """``n`` bytes from the operating system's CSPRNG."""
    if n < 0:
        raise ValueError("n must be non-negative")
    return os.urandom(n)


def constant_time_equal(a: BytesLike, b: BytesLike) -> bool:
    """Compare two byte strings without leaking where they first differ."""
    return hmac.compare_digest(bytes(a), bytes(b))


def b64_encode(data: BytesLike) -> str:
    """Standard base64 text for ``data``."""
    return base64.b64encode(bytes(data)).decode("ascii")


def b64_decode(text: str) -> bytes:
    """Strictly decode base64 text; anything malformed raises ``ValueError``."""
    if not isinstance(text, str):
        raise TypeError("base64 input must be a string")
    try:
        return base64.b64decode(text.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as exc:
        raise ValueError("invalid base64 input") from exc
