"""Wires the stores and services together for one application instance."""

from __future__ import annotations

from dataclasses import dataclass

from ..config import Settings
from ..core.post_processing import KeyStore
from .encryption_service import EncryptionService
from .security_service import SecurityService
from .simulation_service import SimulationService, SimulationStore


@dataclass
class ServiceContainer:
    settings: Settings
    key_store: KeyStore
    simulation_store: SimulationStore
    simulation: SimulationService
    security: SecurityService
    encryption: EncryptionService

    @classmethod
    def build(cls, settings: Settings) -> "ServiceContainer":
        key_store = KeyStore()
        simulation_store = SimulationStore(settings.max_stored_simulations)
        return cls(
            settings=settings,
            key_store=key_store,
            simulation_store=simulation_store,
            simulation=SimulationService(settings, simulation_store, key_store),
            security=SecurityService(settings, simulation_store, key_store),
            encryption=EncryptionService(settings, key_store),
        )
