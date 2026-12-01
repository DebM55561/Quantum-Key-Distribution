"""Runs BB84 simulations from API requests and keeps their results.

Turns a ``SimulationRequest`` into engine objects (channel, noise, attacks,
analyzer, key manager), runs the protocol, and builds a ``SimulationResponse``.
Results are kept in a bounded in-memory store so the security and encryption
endpoints can refer back to them by id.
"""

from __future__ import annotations

import inspect
import math
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import List, Optional

import numpy as np

from ..api.schemas.attack import (
    AttackCatalogResponse,
    AttackConfig,
    AttackInfo,
    AttackParameterInfo,
    AttackReportOut,
    AttackValidationResponse,
)
from ..api.schemas.security import QberOut, SecurityOut
from ..api.schemas.simulation import (
    BitFlipConfig,
    ChannelConfig,
    CountsOut,
    DepolarizingConfig,
    ExpectedOut,
    KeyOut,
    MisalignmentConfig,
    NoiseConfig,
    NoNoiseConfig,
    PauliConfig,
    PhaseFlipConfig,
    ReconciliationOut,
    SimulationListResponse,
    SimulationRequest,
    SimulationResponse,
    SimulationSummary,
)
from ..config import Settings
from ..core.attacks import ATTACK_REGISTRY, AttackManager, BaseAttack, available_attacks, create_attack
from ..core.bb84 import BB84Protocol, BB84Result
from ..core.post_processing import KeyManager, KeyResult, KeyStore
from ..core.quantum_channel import (
    BitFlipNoise,
    CompositeNoise,
    DepolarizingNoise,
    LossModel,
    MisalignmentNoise,
    NoiseModel,
    NoNoise,
    PauliNoise,
    PhaseFlipNoise,
    QuantumChannel,
)
from ..core.security import SecurityAnalyzer
from ..utils.helpers import combine_independent_errors, new_id, utc_now_iso
from ..utils.logger import get_logger
from .errors import NotFoundError, RequestError

log = get_logger("simulation")


# ------------------------------------------------------------ config -> engine
def build_noise_model(cfg: NoiseConfig) -> NoiseModel:
    """Engine noise model for one noise config."""
    if isinstance(cfg, NoNoiseConfig):
        return NoNoise()
    if isinstance(cfg, BitFlipConfig):
        return BitFlipNoise(cfg.p)
    if isinstance(cfg, PhaseFlipConfig):
        return PhaseFlipNoise(cfg.p)
    if isinstance(cfg, DepolarizingConfig):
        return DepolarizingNoise(cfg.p) if cfg.p is not None else DepolarizingNoise.from_qber(cfg.qber)
    if isinstance(cfg, PauliConfig):
        return PauliNoise(cfg.px, cfg.py, cfg.pz)
    if isinstance(cfg, MisalignmentConfig):
        if cfg.error_rate is not None:
            return MisalignmentNoise.from_error_rate(cfg.error_rate)
        return MisalignmentNoise(math.radians(cfg.angle_degrees))
    raise RequestError(f"unsupported noise configuration: {cfg!r}")  # pragma: no cover


def build_channel(cfg: ChannelConfig, rng) -> QuantumChannel:
    models = [build_noise_model(n) for n in cfg.noise]
    noise: Optional[NoiseModel]
    if not models:
        noise = None
    elif len(models) == 1:
        noise = models[0]
    else:
        noise = CompositeNoise(models)
    loss = LossModel.from_fiber(
        cfg.fiber_length_km, cfg.attenuation_db_per_km, cfg.detector_efficiency, cfg.dark_count_prob
    )
    return QuantumChannel(loss=loss, noise=noise, rng=rng)


def expected_baseline_qber(cfg: ChannelConfig) -> float:
    """QBER an honest run over this channel should show.

    Noise models are combined as independent errors (``a + b - 2ab``), which is
    exact for one model and an approximation for several. Dark counts add
    uninformative detections, which are wrong half the time.
    """
    q_noise = 0.0
    for noise_cfg in cfg.noise:
        e = build_noise_model(noise_cfg).expected_qber
        q_noise = combine_independent_errors(q_noise, e or 0.0)

    p_detect = LossModel.from_fiber(
        cfg.fiber_length_km, cfg.attenuation_db_per_km, cfg.detector_efficiency, cfg.dark_count_prob
    ).detection_probability
    dark_clicks = (1.0 - p_detect) * cfg.dark_count_prob
    total_clicks = p_detect + dark_clicks
    dark_share = dark_clicks / total_clicks if total_clicks > 0 else 0.0

    return min((1.0 - dark_share) * q_noise + dark_share * 0.5, 0.499)


def _build_attack(cfg: AttackConfig, rng=None) -> BaseAttack:
    try:
        attack = create_attack(cfg.name, rng=rng, **cfg.parameters)
    except ValueError as exc:
        raise RequestError(str(exc)) from exc
    except TypeError as exc:
        raise RequestError(f"invalid parameters for attack {cfg.name!r}: {exc}") from exc
    attack.enabled = cfg.enabled
    return attack


# ------------------------------------------------------------------- storage
@dataclass
class StoredSimulation:
    """A finished run: the API response plus the raw result for later analysis."""

    response: SimulationResponse
    result: BB84Result
    baseline_qber: float


class SimulationStore:
    """Thread-safe, bounded store; the oldest simulation is evicted first."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._items: "OrderedDict[str, StoredSimulation]" = OrderedDict()
        self._lock = threading.Lock()

    def put(self, sim: StoredSimulation) -> None:
        with self._lock:
            self._items[sim.response.simulation_id] = sim
            while len(self._items) > self.capacity:
                self._items.popitem(last=False)

    def get(self, simulation_id: str) -> StoredSimulation:
        with self._lock:
            try:
                return self._items[simulation_id]
            except KeyError:
                raise NotFoundError(f"no simulation with id {simulation_id!r}") from None

    def delete(self, simulation_id: str) -> None:
        with self._lock:
            if self._items.pop(simulation_id, None) is None:
                raise NotFoundError(f"no simulation with id {simulation_id!r}")

    def recent(self, limit: int) -> List[StoredSimulation]:
        with self._lock:
            return list(reversed(self._items.values()))[:limit]

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


# ------------------------------------------------------------------- service
class SimulationService:
    def __init__(self, settings: Settings, store: SimulationStore, key_store: KeyStore) -> None:
        self.settings = settings
        self.store = store
        self.key_store = key_store

    # attacks -------------------------------------------------------------
    def attack_catalog(self) -> AttackCatalogResponse:
        """Describe every registered attack and its parameters."""
        infos = []
        for name in available_attacks():
            cls = ATTACK_REGISTRY[name]
            params = []
            for p in inspect.signature(cls.__init__).parameters.values():
                if p.name in ("self", "rng") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                    continue
                default = None if p.default is p.empty else p.default
                if not isinstance(default, (int, float, str, bool, type(None))):
                    default = repr(default)
                annotation = None if p.annotation is p.empty else str(p.annotation)
                params.append(AttackParameterInfo(name=p.name, default=default, annotation=annotation))
            description = (inspect.getdoc(cls) or "").split("\n\n")[0].replace("\n", " ")
            try:
                expected = cls().expected_qber
            except Exception:  # an attack with required arguments has no default QBER
                expected = None
            infos.append(
                AttackInfo(name=name, description=description, parameters=params, default_expected_qber=expected)
            )
        return AttackCatalogResponse(attacks=infos)

    def validate_attack(self, cfg: AttackConfig) -> AttackValidationResponse:
        """Check an attack configuration without running anything."""
        attack = _build_attack(cfg)
        return AttackValidationResponse(
            name=attack.name,
            enabled=attack.enabled,
            parameters=attack.parameters(),
            expected_qber=attack.expected_qber,
        )

    # simulations ---------------------------------------------------------
    def run(self, req: SimulationRequest) -> SimulationResponse:
        """Run one simulation and store it."""
        if req.num_qubits > self.settings.max_qubits:
            raise RequestError(
                f"num_qubits {req.num_qubits} exceeds this server's limit of {self.settings.max_qubits}"
            )

        # one independent random stream per component, all derived from the seed
        root = np.random.default_rng(req.seed)
        protocol_rng, channel_rng, key_rng, *attack_rngs = root.spawn(3 + len(req.attacks))

        try:
            channel = build_channel(req.channel, channel_rng)
            attacks = [_build_attack(cfg, rng) for cfg, rng in zip(req.attacks, attack_rngs, strict=True)]
            baseline = (
                req.analyzer.expected_noise_qber
                if req.analyzer.expected_noise_qber is not None
                else expected_baseline_qber(req.channel)
            )
            analyzer = SecurityAnalyzer(
                abort_threshold=req.analyzer.abort_threshold,
                confidence=req.analyzer.confidence,
                expected_noise_qber=baseline,
            )
        except (ValueError, TypeError) as exc:
            if isinstance(exc, RequestError):
                raise
            raise RequestError(str(exc)) from exc

        manager = AttackManager(attacks, channel=channel)
        result = BB84Protocol(
            req.num_qubits, sample_fraction=req.sample_fraction, rng=protocol_rng, transmit=manager
        ).run()

        try:
            report = analyzer.analyze(result)
        except ValueError:  # nothing was disclosed, so there is nothing to estimate
            report = None

        key_result: Optional[KeyResult] = None
        if req.generate_key:
            key_result = KeyManager(analyzer=analyzer, store=self.key_store, rng=key_rng).process(result)
            if key_result.success:
                self._evict_old_keys()

        response = self._build_response(req, result, manager, channel, report, key_result, baseline)
        self.store.put(StoredSimulation(response, result, baseline))
        log.info(
            "simulation %s: %d qubits, sifted %d, qber %s, key %s",
            response.simulation_id,
            req.num_qubits,
            response.counts.sifted,
            "n/a" if report is None else f"{report.estimate.qber:.4f}",
            "none" if key_result is None else key_result.status.value,
        )
        return response

    def get(self, simulation_id: str) -> SimulationResponse:
        return self.store.get(simulation_id).response

    def delete(self, simulation_id: str) -> None:
        self.store.delete(simulation_id)

    def list(self, limit: int = 50) -> SimulationListResponse:
        items = []
        for sim in self.store.recent(limit):
            r = sim.response
            items.append(
                SimulationSummary(
                    simulation_id=r.simulation_id,
                    created_at=r.created_at,
                    num_qubits=r.counts.num_qubits,
                    attacked=any(a.enabled for a in r.attacks),
                    qber=None if r.qber is None else r.qber.qber,
                    security_status=None if r.security is None else r.security.status,
                    key_id=None if r.key is None else r.key.key_id,
                )
            )
        return SimulationListResponse(simulations=items)

    # internals -----------------------------------------------------------
    def _evict_old_keys(self) -> None:
        ids = self.key_store.ids()  # insertion order, oldest first
        for key_id in ids[: max(0, len(ids) - self.settings.max_stored_keys)]:
            self.key_store.remove(key_id)

    @staticmethod
    def _key_out(kr: KeyResult) -> KeyOut:
        rec = kr.reconciliation
        return KeyOut(
            status=kr.status.value,
            success=kr.success,
            reasons=list(kr.reasons),
            key_id=kr.key_id,
            raw_key_length=kr.raw_key_length,
            final_key_length=kr.final_length,
            secret_key_rate=kr.secret_key_rate,
            leaked_bits=kr.leaked_bits,
            verification_passed=kr.verification_passed,
            reconciliation=None
            if rec is None
            else ReconciliationOut(
                leaked_bits=rec.leaked_bits,
                bit_flips=rec.bit_flips,
                initial_errors=rec.initial_errors,
                residual_errors=rec.residual_errors,
                passes=rec.passes,
                block_sizes=list(rec.block_sizes),
                efficiency=rec.reconciliation_efficiency,
            ),
        )

    def _build_response(
        self,
        req: SimulationRequest,
        result: BB84Result,
        manager: AttackManager,
        channel: QuantumChannel,
        report,
        key_result: Optional[KeyResult],
        baseline: float,
    ) -> SimulationResponse:
        sift = result.sift
        sifted = len(sift)
        truth = float(np.mean(sift.alice_bits != sift.bob_bits)) if sifted else None

        attack_reports = []
        for attack in manager.attacks:
            rep = attack.last_report
            knowledge = 0.0
            if rep is not None and sifted:
                knowledge = float(rep.knowledge_mask(result.alice_bases)[sift.indices].mean())
            attack_reports.append(
                AttackReportOut(
                    name=attack.name,
                    enabled=attack.enabled,
                    parameters=attack.parameters(),
                    num_intercepted=0 if rep is None else rep.num_intercepted,
                    interception_rate=0.0 if rep is None else rep.interception_rate,
                    eve_reliable_knowledge_fraction=knowledge,
                )
            )

        return SimulationResponse(
            simulation_id=new_id(),
            created_at=utc_now_iso(),
            config=req,
            counts=CountsOut(
                num_qubits=result.num_qubits,
                detected=sift.num_detected,
                sifted=sifted,
                sample=int(result.sample_indices.size),
                key=result.key_length,
            ),
            detection_rate=result.detection_rate,
            sifting_ratio=result.sifting_ratio,
            ground_truth_qber=truth,
            expected=ExpectedOut(
                detection_rate=channel.loss.expected_detection_rate,
                noise_qber=baseline,
                attack_qber=manager.expected_qber,
            ),
            qber=None if report is None else QberOut(**asdict(report.estimate)),
            security=None if report is None else SecurityOut(**report.to_dict()),
            key=None if key_result is None else self._key_out(key_result),
            attacks=attack_reports,
        )
