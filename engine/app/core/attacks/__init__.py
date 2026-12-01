"""Eavesdropping attacks on the quantum channel."""

from .attack_manager import (
    ATTACK_REGISTRY,
    AttackManager,
    available_attacks,
    create_attack,
    register_attack,
)
from .base_attack import AttackReport, BaseAttack
from .intercept_resend import InterceptResendAttack

__all__ = [
    "ATTACK_REGISTRY",
    "AttackManager",
    "AttackReport",
    "BaseAttack",
    "InterceptResendAttack",
    "available_attacks",
    "create_attack",
    "register_attack",
]
