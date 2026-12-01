"""Errors raised by the services. The API layer turns each into an HTTP response."""

from __future__ import annotations


class ServiceError(Exception):
    """Base class; carries the HTTP status and a machine-readable code."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(ServiceError):
    status_code = 404
    code = "not_found"


class RequestError(ServiceError):
    """The request is well-formed JSON but asks for something invalid."""

    status_code = 422
    code = "invalid_request"


class PayloadTooLargeError(RequestError):
    status_code = 413
    code = "payload_too_large"


class DecryptionFailedError(ServiceError):
    """Authentication failed: wrong key, wrong context, or a tampered message."""

    status_code = 400
    code = "decryption_failed"
