"""Attack registry and the Alice -> Eve -> channel -> Bob pipeline.

``AttackManager`` holds the attacks Eve runs, in order, followed by an optional
channel (noise and loss). Eve is assumed to sit next to Alice with perfect,
lossless access, so the channel acts on whatever she forwards. The manager is
callable and plugs into the protocol's ``transmit`` hook::

    manager = AttackManager(
        [InterceptResendAttack(0.5, rng=1)],
        channel=QuantumChannel.from_fiber(10, rng=2),
    )
    result = BB84Protocol(10_000, rng=3, transmit=manager).run()
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Type, Union

from ..bb84.bases import RngLike
from ..bb84.states import QubitBatch, Reception
from .base_attack import AttackReport, BaseAttack
from .intercept_resend import InterceptResendAttack

ChannelFn = Callable[[QubitBatch], Union[QubitBatch, Reception]]

# name -> attack class. Add new attacks here (or with ``register_attack``).
ATTACK_REGISTRY: Dict[str, Type[BaseAttack]] = {
    InterceptResendAttack.name: InterceptResendAttack,
}


def register_attack(attack_cls: Type[BaseAttack]) -> Type[BaseAttack]:
    """Register an attack class under its ``name`` (usable as a decorator)."""
    if not (isinstance(attack_cls, type) and issubclass(attack_cls, BaseAttack)):
        raise TypeError("attack_cls must be a BaseAttack subclass")
    if attack_cls.name in ("", "base"):
        raise ValueError("attack classes must define a unique `name`")
    ATTACK_REGISTRY[attack_cls.name] = attack_cls
    return attack_cls


def available_attacks() -> List[str]:
    """Names accepted by ``create_attack``."""
    return sorted(ATTACK_REGISTRY)


def create_attack(name: str, rng: RngLike = None, **params: Any) -> BaseAttack:
    """Build an attack by name, e.g. ``create_attack("intercept_resend", interception_probability=0.5)``."""
    try:
        cls = ATTACK_REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown attack {name!r}; available: {', '.join(available_attacks()) or 'none'}"
        ) from None
    return cls(rng=rng, **params)


class AttackManager:
    """Runs a chain of attacks, then the channel, on each transmission."""

    def __init__(
        self,
        attacks: Iterable[BaseAttack] = (),
        channel: Optional[ChannelFn] = None,
    ) -> None:
        self._attacks: List[BaseAttack] = []
        self.channel = channel
        for attack in attacks:
            self.add(attack)

    # ------------------------------------------------------------ configuration
    @property
    def attacks(self) -> List[BaseAttack]:
        """The configured attacks, in execution order (copy of the list)."""
        return list(self._attacks)

    def add(self, attack: BaseAttack) -> "AttackManager":
        """Append an attack to the chain."""
        if not isinstance(attack, BaseAttack):
            raise TypeError(f"expected a BaseAttack, got {type(attack).__name__}")
        self._attacks.append(attack)
        return self

    def add_by_name(self, name: str, rng: RngLike = None, **params: Any) -> BaseAttack:
        """Create a registered attack, append it and return it."""
        attack = create_attack(name, rng=rng, **params)
        self.add(attack)
        return attack

    def clear(self) -> None:
        """Remove every attack (the channel stays)."""
        self._attacks.clear()

    # --------------------------------------------------------------- execution
    def transmit(self, batch: QubitBatch) -> Reception:
        """Pass ``batch`` through every enabled attack, then the channel."""
        for attack in self._attacks:
            if attack.enabled:
                batch = attack.apply(batch)
        out = self.channel(batch) if self.channel is not None else batch
        return out if isinstance(out, Reception) else Reception.all_detected(out)

    __call__ = transmit

    # -------------------------------------------------------------- inspection
    @property
    def reports(self) -> List[AttackReport]:
        """Latest report of each attack that has run, in chain order."""
        return [a.last_report for a in self._attacks if a.last_report is not None]

    @property
    def expected_qber(self) -> Optional[float]:
        """Theoretical QBER from a single enabled attack; None if unknown or several attack."""
        active = [a for a in self._attacks if a.enabled]
        if not active:
            return 0.0
        if len(active) == 1:
            return active[0].expected_qber
        return None

    def describe(self) -> List[Dict[str, Any]]:
        return [a.describe() for a in self._attacks]

    def __repr__(self) -> str:
        return f"AttackManager(attacks={self._attacks!r}, channel={self.channel!r})"
