"""Phase 2 tests: core/quantum_channel."""

import numpy as np
import pytest

from app.core.bb84 import BB84Protocol, QubitBatch, Reception
from app.core.quantum_channel import (
    BitFlipNoise,
    CompositeNoise,
    DepolarizingNoise,
    LossModel,
    MisalignmentNoise,
    NoNoise,
    PauliNoise,
    PhaseFlipNoise,
    QuantumChannel,
    fiber_transmittance,
)


def sifted_error_rate(result):
    return float(np.mean(result.sift.alice_bits != result.sift.bob_bits))


def run_through(noise, n=40000, seed=1):
    channel = QuantumChannel(noise=noise, rng=seed + 100)
    return BB84Protocol(n, rng=seed, transmit=channel).run()


# --------------------------------------------------------------------- noise
class TestPauliNoise:
    def test_validation(self):
        with pytest.raises(ValueError):
            PauliNoise(px=-0.1)
        with pytest.raises(ValueError):
            PauliNoise(px=0.6, py=0.6)
        with pytest.raises(ValueError):
            BitFlipNoise(1.5)

    def test_pauli_matrices_exact(self):
        s = 1 / np.sqrt(2)
        # |0>, |1>, |+>, |->
        batch = QubitBatch.encode([0, 1, 0, 1], [0, 0, 1, 1])
        x = PauliNoise(px=1).apply(batch, 1).vectors
        y = PauliNoise(py=1).apply(batch, 1).vectors
        z = PauliNoise(pz=1).apply(batch, 1).vectors
        assert np.allclose(x, [[0, 1], [1, 0], [s, s], [-s, s]])
        assert np.allclose(y, [[0, 1j], [-1j, 0], [-1j * s, 1j * s], [1j * s, 1j * s]])
        assert np.allclose(z, [[1, 0], [0, -1], [s, -s], [s, s]])

    def test_zero_probability_is_identity(self):
        batch = QubitBatch.encode([0, 1, 1], [0, 1, 0])
        assert np.allclose(PauliNoise().apply(batch, 1).vectors, batch.vectors)

    def test_expected_qber_formula(self):
        assert PauliNoise(px=0.2).expected_qber == pytest.approx(0.1)
        assert PauliNoise(py=0.2).expected_qber == pytest.approx(0.2)
        assert PauliNoise(px=0.1, py=0.1, pz=0.1).expected_qber == pytest.approx(0.2)

    def test_output_is_normalized(self):
        batch = QubitBatch.encode(np.random.default_rng(0).integers(0, 2, 500), np.zeros(500))
        out = PauliNoise(0.3, 0.3, 0.3).apply(batch, 2)
        assert np.allclose(np.linalg.norm(out.vectors, axis=1), 1.0)


class TestNoiseOverProtocol:
    def test_no_noise_is_error_free(self):
        assert sifted_error_rate(run_through(NoNoise(), n=5000)) == 0.0

    def test_bit_flip_only_hits_rectilinear(self):
        res = run_through(BitFlipNoise(1.0), n=5000)
        errors = res.sift.alice_bits != res.sift.bob_bits
        assert np.array_equal(errors, res.alice_bases[res.sift.indices] == 0)

    def test_phase_flip_only_hits_diagonal(self):
        res = run_through(PhaseFlipNoise(1.0), n=5000)
        errors = res.sift.alice_bits != res.sift.bob_bits
        assert np.array_equal(errors, res.alice_bases[res.sift.indices] == 1)

    @pytest.mark.parametrize(
        "noise",
        [
            BitFlipNoise(0.2),
            PhaseFlipNoise(0.2),
            DepolarizingNoise(0.2),
            PauliNoise(0.05, 0.1, 0.05),
            MisalignmentNoise.from_error_rate(0.1),
        ],
        ids=lambda n: repr(n),
    )
    def test_measured_qber_matches_theory(self, noise):
        measured = sifted_error_rate(run_through(noise))
        assert measured == pytest.approx(noise.expected_qber, abs=0.015)

    def test_depolarizing_from_qber(self):
        noise = DepolarizingNoise.from_qber(0.11)
        assert noise.expected_qber == pytest.approx(0.11)
        with pytest.raises(ValueError):
            DepolarizingNoise.from_qber(0.6)

    def test_full_depolarizing_is_random(self):
        assert sifted_error_rate(run_through(DepolarizingNoise(1.0))) == pytest.approx(0.5, abs=0.015)


class TestMisalignment:
    def test_rotation_is_exact(self):
        out = MisalignmentNoise(np.pi / 2).apply(QubitBatch.encode([0], [0]))
        assert np.allclose(out.vectors, [[0, 1]])  # |0> -> |1>

    def test_error_rate_round_trip(self):
        noise = MisalignmentNoise.from_error_rate(0.04)
        assert noise.expected_qber == pytest.approx(0.04)
        assert MisalignmentNoise(0.0).expected_qber == 0.0

    def test_error_hits_both_bases_equally(self):
        res = run_through(MisalignmentNoise.from_error_rate(0.1))
        errors = res.sift.alice_bits != res.sift.bob_bits
        bases = res.alice_bases[res.sift.indices]
        assert errors[bases == 0].mean() == pytest.approx(0.1, abs=0.02)
        assert errors[bases == 1].mean() == pytest.approx(0.1, abs=0.02)


class TestComposite:
    def test_applies_in_order(self):
        # X then Z on |0>: Z X |0> = Z|1> = -|1>
        out = CompositeNoise([PauliNoise(px=1), PauliNoise(pz=1)]).apply(QubitBatch.encode([0], [0]), 1)
        assert np.allclose(out.vectors, [[0, -1]])

    def test_rejects_non_models(self):
        with pytest.raises(TypeError):
            CompositeNoise([BitFlipNoise(0.1), "nope"])


# ---------------------------------------------------------------------- loss
class TestLoss:
    def test_fiber_transmittance(self):
        assert fiber_transmittance(0) == 1.0
        assert fiber_transmittance(50, 0.2) == pytest.approx(0.1)
        assert fiber_transmittance(100, 0.2) == pytest.approx(0.01)
        with pytest.raises(ValueError):
            fiber_transmittance(-1)
        with pytest.raises(ValueError):
            fiber_transmittance(1, -0.1)

    def test_validation(self):
        with pytest.raises(ValueError):
            LossModel(transmittance=1.1)
        with pytest.raises(ValueError):
            LossModel(detector_efficiency=-0.1)
        with pytest.raises(ValueError):
            LossModel(dark_count_prob=2)

    def test_lossless_detects_everything(self):
        batch = QubitBatch.encode([0, 1] * 50, [0, 1] * 50)
        rec = LossModel().apply(batch, 1)
        assert rec.detected.all()
        assert np.allclose(rec.qubits.vectors, batch.vectors)

    def test_total_loss_detects_nothing(self):
        batch = QubitBatch.encode([0, 1] * 50, [0, 1] * 50)
        assert LossModel(transmittance=0.0).apply(batch, 1).num_detected == 0

    def test_detection_rate_matches_transmittance_and_efficiency(self):
        batch = QubitBatch.encode(np.zeros(50000), np.zeros(50000))
        loss = LossModel(transmittance=0.4, detector_efficiency=0.5)
        assert loss.detection_probability == pytest.approx(0.2)
        rate = loss.apply(batch, 3).detected.mean()
        assert rate == pytest.approx(0.2, abs=0.01)

    def test_dark_counts_fill_empty_slots(self):
        n = 50000
        batch = QubitBatch.encode(np.zeros(n), np.zeros(n))
        loss = LossModel(transmittance=0.0, dark_count_prob=0.1)
        rec = loss.apply(batch, 4)
        assert rec.detected.mean() == pytest.approx(0.1, abs=0.01)
        assert loss.expected_detection_rate == pytest.approx(0.1)

    def test_dark_counts_are_uninformative(self):
        # all photons lost, so every sifted event is a dark count: ~50% errors
        channel = QuantumChannel(
            loss=LossModel(transmittance=0.0, dark_count_prob=0.2), rng=7
        )
        res = BB84Protocol(60000, rng=8, transmit=channel).run()
        assert res.sift.detection_rate == pytest.approx(0.2, abs=0.01)
        assert sifted_error_rate(res) == pytest.approx(0.5, abs=0.03)


# ------------------------------------------------------------------- channel
class TestChannel:
    def test_default_channel_is_ideal(self):
        ch = QuantumChannel()
        assert ch.is_ideal
        batch = QubitBatch.encode([0, 1, 0, 1], [0, 0, 1, 1])
        rec = ch(batch)
        assert isinstance(rec, Reception)
        assert rec.detected.all() and np.allclose(rec.qubits.vectors, batch.vectors)

    def test_is_ideal_false_when_configured(self):
        assert not QuantumChannel(noise=BitFlipNoise(0.1)).is_ideal
        assert not QuantumChannel.from_fiber(10).is_ideal
        assert not QuantumChannel(loss=LossModel(dark_count_prob=0.01)).is_ideal

    def test_lossy_channel_end_to_end(self):
        channel = QuantumChannel.from_fiber(50, rng=1)  # 0.2 dB/km * 50 km = 10 dB -> 10%
        res = BB84Protocol(100000, rng=2, transmit=channel).run()
        assert res.detection_rate == pytest.approx(0.1, abs=0.005)
        assert res.sifting_ratio == pytest.approx(0.05, abs=0.005)
        assert res.detected[res.sift.indices].all()  # never keep an undetected slot
        assert np.array_equal(res.alice_key, res.bob_key)  # loss alone adds no errors

    def test_noise_and_loss_together(self):
        channel = QuantumChannel.from_fiber(
            25, detector_efficiency=0.8, noise=DepolarizingNoise.from_qber(0.05), rng=5
        )
        res = BB84Protocol(100000, rng=6, transmit=channel).run()
        expected_detection = fiber_transmittance(25) * 0.8
        assert res.detection_rate == pytest.approx(expected_detection, abs=0.01)
        assert sifted_error_rate(res) == pytest.approx(0.05, abs=0.01)

    def test_reproducible_with_seeds(self):
        def run(seed):
            ch = QuantumChannel.from_fiber(20, noise=DepolarizingNoise(0.1), rng=seed)
            return BB84Protocol(3000, rng=11, transmit=ch).run()

        a, b, c = run(1), run(1), run(2)
        assert np.array_equal(a.bob_bits, b.bob_bits) and np.array_equal(a.detected, b.detected)
        assert not np.array_equal(a.detected, c.detected)

    def test_transmit_preserves_length(self):
        ch = QuantumChannel.from_fiber(30, noise=DepolarizingNoise(0.2), rng=1)
        batch = QubitBatch.encode(np.zeros(777), np.zeros(777))
        assert len(ch.transmit(batch)) == 777
