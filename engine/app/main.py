"""FastAPI entry point.

Run with::

    uvicorn app.main:app --host 0.0.0.0 --port 8000

Interactive docs are served at ``/docs`` unless ``BB84_DOCS_ENABLED=false``.
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api.routes import attacks, encryption, security, simulation
from .config import Settings, get_settings
from .services.container import ServiceContainer
from .services.errors import ServiceError
from .utils.logger import configure_logging, get_logger

API_PREFIX = "/api"


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Build an application with its own settings and its own in-memory stores."""
    settings = settings if settings is not None else get_settings()
    configure_logging(settings.log_level)
    log = get_logger("main")

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description=(
            "Simulate the BB84 quantum key distribution protocol, attack it, measure the damage, "
            "distill a key and use it for AES-GCM encryption."
        ),
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.settings = settings
    app.state.container = ServiceContainer.build(settings)

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.exception_handler(ServiceError)
    async def _service_error(_: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code, content={"error": {"code": exc.code, "message": exc.message}}
        )

    for module in (simulation, attacks, security, encryption):
        app.include_router(module.router, prefix=API_PREFIX)

    @app.get("/health", tags=["meta"], summary="Liveness check")
    def health() -> dict:
        return {"status": "ok", "version": settings.version, "environment": settings.environment}

    @app.get("/", tags=["meta"], summary="About this service")
    def root() -> dict:
        return {
            "name": settings.app_name,
            "version": settings.version,
            "docs": "/docs" if settings.docs_enabled else None,
            "api": API_PREFIX,
        }

    log.info("%s %s ready (environment: %s)", settings.app_name, settings.version, settings.environment)
    return app


app = create_app()
