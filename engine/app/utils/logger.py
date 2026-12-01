"""Logging setup. All engine loggers live under the ``bb84`` namespace."""

from __future__ import annotations

import logging

_ROOT = "bb84"
_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Attach one stream handler to the ``bb84`` logger and set its level (idempotent)."""
    logger = logging.getLogger(_ROOT)
    logger.setLevel(level.upper())
    if not any(getattr(h, "_bb84", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler._bb84 = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Logger for a module, e.g. ``get_logger("simulation")`` -> ``bb84.simulation``."""
    return logging.getLogger(f"{_ROOT}.{name}")
