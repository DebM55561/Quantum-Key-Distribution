"""FastAPI dependencies."""

from __future__ import annotations

from fastapi import Request

from ..services.container import ServiceContainer


def get_container(request: Request) -> ServiceContainer:
    """The service container of the running application."""
    return request.app.state.container
