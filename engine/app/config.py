"""Engine configuration, read from ``BB84_*`` environment variables.

Every setting has a default, so the engine runs with no configuration at all.
See ``.env.example`` for the full list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping, Optional, Tuple

ENV_PREFIX = "BB84_"


def _read(env: Mapping[str, str], name: str, default, cast):
    raw = env.get(ENV_PREFIX + name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return cast(raw.strip())
    except ValueError as exc:
        raise ValueError(f"invalid value for {ENV_PREFIX}{name}: {raw!r}") from exc


def _to_bool(text: str) -> bool:
    lowered = text.lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(text)


def _to_list(text: str) -> Tuple[str, ...]:
    return tuple(part.strip() for part in text.split(",") if part.strip())


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the API and the services behind it.

    Attributes:
        app_name / version / environment: shown by the root and health endpoints.
        log_level: standard logging level name.
        max_qubits: largest simulation a request may ask for.
        max_stored_simulations / max_stored_keys: in-memory capacity; the
            oldest entries are evicted first.
        max_plaintext_bytes: largest message the encrypt endpoint accepts.
        cors_origins: allowed browser origins (empty disables CORS).
        docs_enabled: serve the interactive docs at ``/docs``.
    """

    app_name: str = "BB84 Security Testing Engine"
    version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"
    max_qubits: int = 1_000_000
    max_stored_simulations: int = 100
    max_stored_keys: int = 100
    max_plaintext_bytes: int = 1_000_000
    cors_origins: Tuple[str, ...] = ()
    docs_enabled: bool = True

    def __post_init__(self) -> None:
        for name in ("max_qubits", "max_stored_simulations", "max_stored_keys", "max_plaintext_bytes"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.log_level.upper() not in ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"):
            raise ValueError(f"unknown log level {self.log_level!r}")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "Settings":
        """Build settings from ``env`` (defaults to ``os.environ``)."""
        env = os.environ if env is None else env
        d = cls()
        return cls(
            app_name=_read(env, "APP_NAME", d.app_name, str),
            version=d.version,
            environment=_read(env, "ENVIRONMENT", d.environment, str),
            log_level=_read(env, "LOG_LEVEL", d.log_level, str.upper),
            max_qubits=_read(env, "MAX_QUBITS", d.max_qubits, int),
            max_stored_simulations=_read(env, "MAX_STORED_SIMULATIONS", d.max_stored_simulations, int),
            max_stored_keys=_read(env, "MAX_STORED_KEYS", d.max_stored_keys, int),
            max_plaintext_bytes=_read(env, "MAX_PLAINTEXT_BYTES", d.max_plaintext_bytes, int),
            cors_origins=_read(env, "CORS_ORIGINS", d.cors_origins, _to_list),
            docs_enabled=_read(env, "DOCS_ENABLED", d.docs_enabled, _to_bool),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, read from the environment once."""
    return Settings.from_env()
