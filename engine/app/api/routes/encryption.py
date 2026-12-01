"""Stored keys and AES-GCM encryption with them."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from ...services.container import ServiceContainer
from ..deps import get_container
from ..schemas.encryption import (
    DecryptRequest,
    DecryptResponse,
    EncryptRequest,
    EncryptResponse,
    KeyInfo,
    KeyListResponse,
)

router = APIRouter(prefix="/encryption", tags=["encryption"])


@router.get("/keys", response_model=KeyListResponse, summary="List stored keys")
def list_keys(c: ServiceContainer = Depends(get_container)) -> KeyListResponse:
    return c.encryption.list_keys()


@router.get("/keys/{key_id}", response_model=KeyInfo, summary="Describe a stored key")
def get_key(key_id: str, c: ServiceContainer = Depends(get_container)) -> KeyInfo:
    return c.encryption.get_key(key_id)


@router.delete("/keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a stored key")
def delete_key(key_id: str, c: ServiceContainer = Depends(get_container)) -> Response:
    c.encryption.delete_key(key_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/encrypt", response_model=EncryptResponse, summary="Encrypt with a stored key")
def encrypt(req: EncryptRequest, c: ServiceContainer = Depends(get_container)) -> EncryptResponse:
    """The AES key is derived from the QKD key with HKDF-SHA256 and a fresh public salt, which is returned
    with the message. Alice's copy is used by default."""
    return c.encryption.encrypt(req)


@router.post("/decrypt", response_model=DecryptResponse, summary="Decrypt with a stored key")
def decrypt(req: DecryptRequest, c: ServiceContainer = Depends(get_container)) -> DecryptResponse:
    """Bob's copy is used by default. Fails with 400 if the key, salt or context is wrong, or if the
    message was altered in any way."""
    return c.encryption.decrypt(req)
