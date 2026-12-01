"""AES-GCM encryption with keys distilled by BB84 (referenced by key id)."""

from __future__ import annotations

from typing import List

from ..api.schemas.encryption import (
    DecryptRequest,
    DecryptResponse,
    EncryptedMessageModel,
    EncryptRequest,
    EncryptResponse,
    KeyInfo,
    KeyListResponse,
)
from ..config import Settings
from ..core.encryption import (
    AESEngine,
    DecryptionError,
    EncryptedMessage,
    KeyDerivationError,
    b64_decode,
    b64_encode,
    generate_salt,
    security_level_bits,
)
from ..core.post_processing import KeyResult, KeyStore
from ..utils.logger import get_logger
from .errors import DecryptionFailedError, NotFoundError, PayloadTooLargeError, RequestError

log = get_logger("encryption")


class EncryptionService:
    def __init__(self, settings: Settings, key_store: KeyStore) -> None:
        self.settings = settings
        self.key_store = key_store

    # keys ----------------------------------------------------------------
    def _key(self, key_id: str) -> KeyResult:
        try:
            return self.key_store.get(key_id)
        except KeyError:
            raise NotFoundError(f"no key with id {key_id!r}") from None

    @staticmethod
    def _info(key_id: str, kr: KeyResult) -> KeyInfo:
        return KeyInfo(
            key_id=key_id,
            final_key_length=kr.final_length,
            raw_key_length=kr.raw_key_length,
            leaked_bits=kr.leaked_bits,
            secret_key_rate=kr.secret_key_rate,
            security_level_bits=security_level_bits(kr.final_length),
        )

    def list_keys(self) -> KeyListResponse:
        keys: List[KeyInfo] = []
        for key_id in reversed(self.key_store.ids()):  # newest first
            try:
                keys.append(self._info(key_id, self.key_store.get(key_id)))
            except KeyError:  # evicted while listing
                continue
        return KeyListResponse(keys=keys)

    def get_key(self, key_id: str) -> KeyInfo:
        return self._info(key_id, self._key(key_id))

    def delete_key(self, key_id: str) -> None:
        self._key(key_id)  # 404 if missing
        self.key_store.remove(key_id)

    # encryption ----------------------------------------------------------
    def _engine(self, kr: KeyResult, party: str, salt: bytes, context: str) -> AESEngine:
        key_bits = kr.alice_key if party == "alice" else kr.bob_key
        try:
            return AESEngine.from_key_bits(key_bits, salt=salt, context=context.encode("utf-8"))
        except KeyDerivationError as exc:
            raise RequestError(f"this key cannot be used for encryption: {exc}") from exc

    def encrypt(self, req: EncryptRequest) -> EncryptResponse:
        plaintext = req.plaintext.encode("utf-8")
        if len(plaintext) > self.settings.max_plaintext_bytes:
            raise PayloadTooLargeError(
                f"plaintext is {len(plaintext)} bytes; the limit is {self.settings.max_plaintext_bytes}"
            )
        kr = self._key(req.key_id)
        salt = generate_salt()
        engine = self._engine(kr, req.party, salt, req.context)
        message = engine.encrypt(plaintext, associated_data=req.associated_data.encode("utf-8"))
        log.info("encrypted %d bytes with key %s (%s)", len(plaintext), req.key_id, req.party)
        return EncryptResponse(
            key_id=req.key_id,
            party=req.party,
            context=req.context,
            salt=b64_encode(salt),
            message=EncryptedMessageModel(**message.to_dict()),
            security_level_bits=security_level_bits(kr.final_length),
        )

    def decrypt(self, req: DecryptRequest) -> DecryptResponse:
        try:
            salt = b64_decode(req.salt)
            message = EncryptedMessage.from_dict(req.message.model_dump())
        except ValueError as exc:
            raise RequestError(f"malformed message: {exc}") from exc
        if len(salt) == 0:
            raise RequestError("salt must not be empty")

        kr = self._key(req.key_id)
        engine = self._engine(kr, req.party, salt, req.context)
        try:
            data = engine.decrypt(message)
        except DecryptionError:
            log.warning("decryption failed for key %s (%s)", req.key_id, req.party)
            raise DecryptionFailedError(
                "authentication failed: wrong key or context, or the message was altered"
            ) from None
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        return DecryptResponse(key_id=req.key_id, party=req.party, plaintext=text, plaintext_b64=b64_encode(data))
