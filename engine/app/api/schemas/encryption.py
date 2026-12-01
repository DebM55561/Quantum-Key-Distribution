"""Schemas for key lookup and AES-GCM encryption."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class EncryptedMessageModel(BaseModel):
    """An AES-GCM message as sent over the public channel (all fields base64)."""

    model_config = ConfigDict(extra="forbid")

    nonce: str
    ciphertext: str = Field(description="Encrypted data followed by the 16-byte tag.")
    associated_data: str = ""


class EncryptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key_id: str
    plaintext: str
    associated_data: str = Field("", description="Authenticated but not encrypted (UTF-8 text).")
    context: str = Field("", description="Key-derivation label; both sides must use the same one.")
    party: Literal["alice", "bob"] = Field("alice", description="Whose copy of the QKD key to use.")


class EncryptResponse(BaseModel):
    key_id: str
    party: str
    context: str
    salt: str = Field(description="Public HKDF salt (base64); the receiver needs it to derive the key.")
    message: EncryptedMessageModel
    security_level_bits: int


class DecryptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key_id: str
    message: EncryptedMessageModel
    salt: str
    context: str = ""
    party: Literal["alice", "bob"] = Field("bob", description="Whose copy of the QKD key to use.")


class DecryptResponse(BaseModel):
    key_id: str
    party: str
    plaintext: Optional[str] = Field(None, description="UTF-8 text, or null if the data is not valid UTF-8.")
    plaintext_b64: str


class KeyInfo(BaseModel):
    """A stored key. The key bits themselves are never exposed."""

    key_id: str
    final_key_length: int
    raw_key_length: int
    leaked_bits: int
    secret_key_rate: float
    security_level_bits: int


class KeyListResponse(BaseModel):
    keys: List[KeyInfo]
