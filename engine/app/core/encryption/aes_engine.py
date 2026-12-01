"""AES-GCM authenticated encryption.

GCM provides confidentiality and integrity in one step: any change to the
ciphertext, nonce or associated data makes decryption fail. Each message gets a
fresh random 96-bit nonce. Reusing a nonce under the same key would break GCM,
so the engine remembers the nonces it has used and refuses repeats.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Dict, Optional, Set, Union

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from numpy.typing import ArrayLike

from .crypto_utils import BytesLike, b64_decode, b64_encode, ensure_bytes, secure_random_bytes
from .key_derivation import derive_aes_key

NONCE_SIZE = 12  # bytes (96 bits), the size GCM is designed for
TAG_SIZE = 16  # bytes
VALID_KEY_SIZES = (16, 24, 32)


class DecryptionError(Exception):
    """Authentication failed: wrong key, or the message was altered.

    The cause is deliberately not distinguished, so failures reveal nothing.
    """


@dataclass(frozen=True)
class EncryptedMessage:
    """An AES-GCM message as it travels over the public channel.

    Attributes:
        nonce: the 96-bit nonce (public).
        ciphertext: encrypted data followed by the 16-byte authentication tag.
        associated_data: authenticated but unencrypted data (public).
    """

    nonce: bytes
    ciphertext: bytes
    associated_data: bytes = b""

    def __post_init__(self) -> None:
        if len(self.nonce) != NONCE_SIZE:
            raise ValueError(f"nonce must be {NONCE_SIZE} bytes, got {len(self.nonce)}")
        if len(self.ciphertext) < TAG_SIZE:
            raise ValueError(f"ciphertext must include the {TAG_SIZE}-byte tag")

    @property
    def tag(self) -> bytes:
        return self.ciphertext[-TAG_SIZE:]

    @property
    def body(self) -> bytes:
        """The encrypted data without the tag; same length as the plaintext."""
        return self.ciphertext[:-TAG_SIZE]

    def to_dict(self) -> Dict[str, str]:
        """JSON-friendly form with base64 fields."""
        return {
            "nonce": b64_encode(self.nonce),
            "ciphertext": b64_encode(self.ciphertext),
            "associated_data": b64_encode(self.associated_data),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EncryptedMessage":
        """Rebuild a message from ``to_dict`` output; malformed input raises ``ValueError``."""
        try:
            return cls(
                nonce=b64_decode(data["nonce"]),
                ciphertext=b64_decode(data["ciphertext"]),
                associated_data=b64_decode(data.get("associated_data", "")),
            )
        except KeyError as exc:
            raise ValueError(f"missing field {exc.args[0]!r}") from exc


class AESEngine:
    """AES-GCM encryption and decryption under one key.

    Args:
        key: 16, 24 or 32 bytes (AES-128/192/256).
    """

    def __init__(self, key: BytesLike) -> None:
        key = bytes(key)
        if len(key) not in VALID_KEY_SIZES:
            raise ValueError(f"AES key must be 16, 24 or 32 bytes, got {len(key)}")
        self._aead = AESGCM(key)
        self.key_size = len(key)
        self._used_nonces: Set[bytes] = set()
        self._lock = threading.Lock()

    @classmethod
    def from_key_bits(
        cls,
        key_bits: ArrayLike,
        salt: Optional[BytesLike] = None,
        context: BytesLike = b"",
        key_size: int = 32,
    ) -> "AESEngine":
        """Build an engine from a QKD key by deriving the AES key with HKDF."""
        return cls(derive_aes_key(key_bits, key_size, salt, context))

    def _fresh_nonce(self) -> bytes:
        with self._lock:
            while True:
                nonce = secure_random_bytes(NONCE_SIZE)
                if nonce not in self._used_nonces:
                    self._used_nonces.add(nonce)
                    return nonce

    def encrypt(
        self,
        plaintext: Union[BytesLike, str],
        associated_data: BytesLike = b"",
        nonce: Optional[BytesLike] = None,
    ) -> EncryptedMessage:
        """Encrypt and authenticate ``plaintext`` (strings are UTF-8 encoded).

        ``nonce`` is for known-answer tests only; leave it out so a fresh random
        nonce is used. A nonce this engine has already used is rejected.
        """
        data = ensure_bytes(plaintext)
        aad = bytes(associated_data)
        if nonce is None:
            n = self._fresh_nonce()
        else:
            n = bytes(nonce)
            if len(n) != NONCE_SIZE:
                raise ValueError(f"nonce must be {NONCE_SIZE} bytes, got {len(n)}")
            with self._lock:
                if n in self._used_nonces:
                    raise ValueError("nonce already used with this key; reuse would break AES-GCM")
                self._used_nonces.add(n)
        return EncryptedMessage(n, self._aead.encrypt(n, data, aad or None), aad)

    def decrypt(self, message: EncryptedMessage, associated_data: Optional[BytesLike] = None) -> bytes:
        """Verify and decrypt ``message``.

        Associated data defaults to the one carried in the message; pass it
        explicitly to bind the message to context agreed out of band.

        Raises:
            DecryptionError: if authentication fails for any reason.
        """
        aad = message.associated_data if associated_data is None else bytes(associated_data)
        try:
            return self._aead.decrypt(message.nonce, message.ciphertext, aad or None)
        except InvalidTag:
            raise DecryptionError("authentication failed: wrong key or tampered message") from None

    def decrypt_text(self, message: EncryptedMessage, associated_data: Optional[BytesLike] = None) -> str:
        """``decrypt`` and decode the result as UTF-8."""
        return self.decrypt(message, associated_data).decode("utf-8")

    def __repr__(self) -> str:  # never show key material
        return f"AESEngine(AES-{self.key_size * 8}-GCM)"
