"""Phase 3 tests: core/attacks."""

import numpy as np
import pytest

from app.core.attacks import (
    ATTACK_REGISTRY,
    AttackManager,
    AttackReport,
    BaseAttack,
    InterceptResendAttack,
    available_attacks,
    create_attack,
    register_attack,
)
from app.core.bb84 import Basis, BB84Protocol, QubitBatch, Reception
from app.core.quantum_channel import DepolarizingNoise, QuantumChannel


def sifted_error_rate(result):
    return float(np.mean(result.sift.alice_bits != result.sift.bob_bits))


def run_attack(attack, n=40000, seed=1, channel=None):
    manager = AttackManager([attack], channel=channel)
    proto = BB84Protocol(n, rng=seed, transmit=manager)
    return proto, manager, proto.run()


# --------------------------------------------------------- intercept-resend
class TestInterceptResend:
    def test_validation(self):
        with pytest.raises(ValueError):
            InterceptResendAttack(interception_probability=1.2)
        with pytest.raises(ValueError):
            InterceptResendAttack(interception_probability=-0.1)
        with pytest.raises(ValueError):
            InterceptResendAttack(eve_basis=2)

    def test_no_interception_changes_nothing(self):
        proto, manager, res = run_attack(InterceptResendAttack(0.0, rng=2), n=5000)
        assert sifted_error_rate(res) == 0.0
        assert manager.reports[0].num_intercepted == 0

    def test_full_attack_induces_25_percent_qber(self):
        _, _, res = run_attack(InterceptResendAttack(1.0, rng=2))
        assert sifted_error_rate(res) == pytest.approx(0.25, abs=0.012)

    @pytest.mark.parametrize("p", [0.2, 0.5, 0.8])
    def test_partial_attack_induces_p_over_4(self, p):
        attack = InterceptResendAttack(p, rng=3)
        _, _, res = run_attack(attack)
        assert attack.expected_qber == pytest.approx(p / 4)
        assert sifted_error_rate(res) == pytest.approx(p / 4, abs=0.012)

    def test_interception_rate_matches_probability(self):
        attack = InterceptResendAttack(0.3, rng=4)
        _, manager, _ = run_attack(attack)
        assert manager.reports[0].interception_rate == pytest.approx(0.3, abs=0.01)

    @pytest.mark.parametrize("basis", [Basis.RECTILINEAR, Basis.DIAGONAL])
    def test_fixed_basis_only_disturbs_conjugate_states(self, basis):
        proto, _, res = run_attack(InterceptResendAttack(1.0, eve_basis=basis, rng=5))
        errors = res.sift.alice_bits != res.sift.bob_bits
        alice_bases = res.alice_bases[res.sift.indices]
        same = alice_bases == int(basis)
        assert not errors[same].any()  # Eve's basis was right: undisturbed
        assert errors[~same].mean() == pytest.approx(0.5, abs=0.02)
        assert sifted_error_rate(res) == pytest.approx(0.25, abs=0.012)

    def test_resent_states_are_basis_states_of_eves_choice(self):
        attack = InterceptResendAttack(1.0, rng=6)
        sent = QubitBatch.encode([0, 1, 0, 1] * 25, [0, 0, 1, 1] * 25)
        out = attack(sent)
        rep = attack.last_report
        expected = QubitBatch.encode(rep.eve_bits, rep.eve_bases)
        assert np.allclose(out.vectors, expected.vectors)

    def test_untouched_qubits_pass_through_exactly(self):
        attack = InterceptResendAttack(0.5, rng=7)
        sent = QubitBatch.encode([0, 1, 0, 1] * 100, [0, 0, 1, 1] * 100)
        out = attack(sent)
        untouched = ~attack.last_report.intercepted
        assert untouched.any()
        assert np.allclose(out.vectors[untouched], sent.vectors[untouched])

    def test_report_zeroes_untouched_positions(self):
        attack = InterceptResendAttack(0.5, rng=8)
        attack(QubitBatch.encode(np.zeros(200), np.zeros(200)))
        rep = attack.last_report
        assert not rep.eve_bits[~rep.intercepted].any()
        assert not rep.eve_bases[~rep.intercepted].any()

    def test_parameters_and_describe(self):
        a = InterceptResendAttack(0.4, eve_basis=Basis.DIAGONAL)
        assert a.parameters() == {"interception_probability": 0.4, "eve_basis": "diagonal"}
        assert a.describe() == {
            "name": "intercept_resend",
            "enabled": True,
            "parameters": a.parameters(),
        }
        assert InterceptResendAttack().parameters()["eve_basis"] is None


class TestEveKnowledge:
    def test_eve_reliably_knows_half_the_sifted_key(self):
        attack = InterceptResendAttack(1.0, rng=9)
        proto, manager, res = run_attack(attack)
        rep = manager.reports[0]
        known = rep.knowledge_mask(res.alice_bases)[res.sift.indices]
        assert known.mean() == pytest.approx(0.5, abs=0.02)

        # where Eve's basis matched, her bit equals Alice's
        alice_bits = res.alice_bits
        mask = rep.knowledge_mask(res.alice_bases)
        assert np.array_equal(rep.eve_bits[mask], alice_bits[mask])

    def test_eve_guesses_are_a_coin_flip_with_wrong_basis(self):
        attack = InterceptResendAttack(1.0, rng=10)
        _, manager, res = run_attack(attack)
        rep = manager.reports[0]
        wrong = rep.intercepted & (rep.eve_bases != res.alice_bases)
        assert np.mean(rep.eve_bits[wrong] == res.alice_bits[wrong]) == pytest.approx(0.5, abs=0.02)

    def test_knowledge_mask_length_checked(self):
        attack = InterceptResendAttack(1.0, rng=1)
        attack(QubitBatch.encode([0, 1], [0, 0]))
        with pytest.raises(ValueError):
            attack.last_report.knowledge_mask([0])

    def test_no_interception_means_no_knowledge(self):
        attack = InterceptResendAttack(0.0, rng=1)
        attack(QubitBatch.encode([0, 1, 1], [0, 1, 0]))
        assert not attack.last_report.knowledge_mask([0, 1, 0]).any()


# ------------------------------------------------------------------ manager
class TestManager:
    def test_empty_manager_without_channel_is_ideal(self):
        manager = AttackManager()
        batch = QubitBatch.encode([0, 1, 0, 1], [0, 0, 1, 1])
        out = manager(batch)
        assert isinstance(out, Reception) and out.detected.all()
        assert np.allclose(out.qubits.vectors, batch.vectors)
        assert manager.expected_qber == 0.0 and manager.reports == []

    def test_add_validates_type(self):
        with pytest.raises(TypeError):
            AttackManager().add("not an attack")
        with pytest.raises(TypeError):
            AttackManager(["nope"])

    def test_add_by_name_and_describe(self):
        manager = AttackManager()
        attack = manager.add_by_name("intercept_resend", rng=1, interception_probability=0.5)
        assert isinstance(attack, InterceptResendAttack)
        assert manager.attacks == [attack]
        assert manager.describe()[0]["parameters"]["interception_probability"] == 0.5
        assert manager.expected_qber == pytest.approx(0.125)

    def test_attacks_property_is_a_copy(self):
        manager = AttackManager([InterceptResendAttack(rng=1)])
        manager.attacks.clear()
        assert len(manager.attacks) == 1

    def test_clear(self):
        manager = AttackManager([InterceptResendAttack(rng=1)])
        manager.clear()
        assert manager.attacks == []

    def test_disabled_attack_is_skipped(self):
        attack = InterceptResendAttack(1.0, rng=2)
        attack.enabled = False
        _, manager, res = run_attack(attack, n=5000)
        assert sifted_error_rate(res) == 0.0
        assert manager.reports == [] and manager.expected_qber == 0.0

    def test_two_eavesdroppers_induce_37_5_percent(self):
        # Markov chain over {right state, wrong bit, wrong basis} gives 3/8.
        manager = AttackManager(
            [InterceptResendAttack(1.0, rng=11), InterceptResendAttack(1.0, rng=12)]
        )
        res = BB84Protocol(40000, rng=13, transmit=manager).run()
        assert sifted_error_rate(res) == pytest.approx(0.375, abs=0.015)
        assert len(manager.reports) == 2
        assert manager.expected_qber is None  # no closed form claimed for chains

    def test_channel_noise_adds_to_attack(self):
        # independent error sources combine: e = a + b - 2ab
        channel = QuantumChannel(noise=DepolarizingNoise.from_qber(0.05), rng=20)
        _, _, res = run_attack(InterceptResendAttack(1.0, rng=21), channel=channel)
        expected = 0.25 + 0.05 - 2 * 0.25 * 0.05
        assert sifted_error_rate(res) == pytest.approx(expected, abs=0.012)

    def test_channel_loss_passes_through_detection_mask(self):
        channel = QuantumChannel.from_fiber(50, rng=22)  # 10% transmittance
        _, _, res = run_attack(InterceptResendAttack(1.0, rng=23), n=100000, channel=channel)
        assert res.detection_rate == pytest.approx(0.1, abs=0.006)
        assert res.detected[res.sift.indices].all()
        assert sifted_error_rate(res) == pytest.approx(0.25, abs=0.03)

    def test_eve_acts_before_the_channel(self):
        # Eve sees every photon even when the fiber is very lossy.
        channel = QuantumChannel.from_fiber(100, rng=24)  # 1% transmittance
        _, manager, _ = run_attack(InterceptResendAttack(1.0, rng=25), n=5000, channel=channel)
        assert manager.reports[0].num_intercepted == 5000

    def test_reproducible_with_seeds(self):
        def run():
            manager = AttackManager([InterceptResendAttack(0.6, rng=30)])
            return BB84Protocol(3000, rng=31, transmit=manager).run()

        a, b = run(), run()
        assert np.array_equal(a.bob_bits, b.bob_bits)


# ----------------------------------------------------------------- registry
class TestRegistry:
    def test_available_and_create(self):
        assert "intercept_resend" in available_attacks()
        attack = create_attack("intercept_resend", rng=1, interception_probability=0.7)
        assert attack.interception_probability == 0.7

    def test_unknown_attack(self):
        with pytest.raises(ValueError, match="unknown attack"):
            create_attack("teleport")

    def test_register_custom_attack(self):
        @register_attack
        class DropAllAttack(BaseAttack):
            name = "test_drop_all"

            def _attack(self, batch):
                n = len(batch)
                flags = np.ones(n, dtype=bool)
                zeros = np.zeros(n, dtype=np.uint8)
                return QubitBatch.encode(zeros, zeros), AttackReport(self.name, flags, zeros, zeros)

        try:
            attack = create_attack("test_drop_all")
            out = attack(QubitBatch.encode([1, 1], [0, 0]))
            assert np.allclose(out.vectors, [[1, 0], [1, 0]])
            assert attack.last_report.num_intercepted == 2
        finally:
            ATTACK_REGISTRY.pop("test_drop_all", None)

    def test_register_rejects_bad_classes(self):
        with pytest.raises(TypeError):
            register_attack(int)

        class Nameless(BaseAttack):
            def _attack(self, batch):  # pragma: no cover
                raise NotImplementedError

        with pytest.raises(ValueError):
            register_attack(Nameless)

    def test_attack_must_preserve_length(self):
        class Shrink(BaseAttack):
            name = "shrink"

            def _attack(self, batch):
                z = np.zeros(1, dtype=np.uint8)
                return QubitBatch(batch.vectors[:1]), AttackReport(self.name, z.astype(bool), z, z)

        with pytest.raises(ValueError):
            Shrink()(QubitBatch.encode([0, 1], [0, 0]))
