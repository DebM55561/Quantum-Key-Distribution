"""Phase 1 tests: core/bb84."""

import numpy as np
import pytest

from app.core.bb84 import (
    Alice,
    Basis,
    BB84Protocol,
    Bob,
    QubitBatch,
    Reception,
    as_binary_array,
    bases_to_symbols,
    basis_vectors,
    random_bases,
    random_bits,
    sift,
    split_sample,
    state_label,
)


# --------------------------------------------------------------------- bases
class TestBases:
    def test_random_arrays_are_binary_uint8(self):
        for arr in (random_bits(1000, 1), random_bases(1000, 2)):
            assert arr.dtype == np.uint8
            assert arr.shape == (1000,)
            assert set(np.unique(arr)) <= {0, 1}

    def test_seed_is_reproducible(self):
        assert np.array_equal(random_bits(64, 7), random_bits(64, 7))
        assert not np.array_equal(random_bits(64, 7), random_bits(64, 8))

    def test_roughly_uniform(self):
        assert abs(random_bits(20000, 3).mean() - 0.5) < 0.02

    def test_zero_length_ok_negative_rejected(self):
        assert random_bits(0).size == 0
        with pytest.raises(ValueError):
            random_bits(-1)
        with pytest.raises(TypeError):
            random_bits(2.5)

    def test_as_binary_array_validation(self):
        assert as_binary_array([0, 1, True, False]).tolist() == [0, 1, 1, 0]
        with pytest.raises(ValueError):
            as_binary_array([0, 2])
        with pytest.raises(ValueError):
            as_binary_array([[0, 1]])
        with pytest.raises(ValueError):
            as_binary_array([0.5])

    def test_symbols(self):
        assert Basis.RECTILINEAR.symbol == "+"
        assert Basis.DIAGONAL.symbol == "x"
        assert bases_to_symbols([0, 1, 1, 0]) == "+xx+"


# -------------------------------------------------------------------- states
class TestStates:
    @pytest.mark.parametrize("basis", [0, 1])
    def test_basis_is_orthonormal(self, basis):
        b = basis_vectors(basis)
        gram = b.conj() @ b.T
        assert np.allclose(gram, np.eye(2))

    def test_bases_are_mutually_unbiased(self):
        z, x = basis_vectors(0), basis_vectors(1)
        overlaps = np.abs(z.conj() @ x.T) ** 2
        assert np.allclose(overlaps, 0.5)

    def test_encode_known_states(self):
        s = 1 / np.sqrt(2)
        batch = QubitBatch.encode([0, 1, 0, 1], [0, 0, 1, 1])
        expected = np.array([[1, 0], [0, 1], [s, s], [s, -s]], dtype=complex)
        assert np.allclose(batch.vectors, expected)
        assert [state_label(b, k) for b, k in [(0, 0), (1, 0), (0, 1), (1, 1)]] == [
            "|0>",
            "|1>",
            "|+>",
            "|->",
        ]

    def test_encode_length_mismatch(self):
        with pytest.raises(ValueError):
            QubitBatch.encode([0, 1], [0])

    def test_rejects_unnormalized(self):
        with pytest.raises(ValueError):
            QubitBatch(np.array([[1.0, 1.0]]))

    def test_matching_basis_is_deterministic(self):
        bits = random_bits(5000, 1)
        bases = random_bases(5000, 2)
        batch = QubitBatch.encode(bits, bases)
        assert np.array_equal(batch.measure(bases, 3), bits)

    def test_conjugate_basis_is_a_fair_coin(self):
        bits = random_bits(20000, 1)
        bases = random_bases(20000, 2)
        batch = QubitBatch.encode(bits, bases)
        out = batch.measure(1 - bases, 3)
        assert np.allclose(batch.probability_zero(1 - bases), 0.5)
        assert abs(out.mean() - 0.5) < 0.02
        # the outcome should be uncorrelated with the encoded bit
        assert abs(np.mean(out == bits) - 0.5) < 0.02

    def test_measure_wrong_length(self):
        with pytest.raises(ValueError):
            QubitBatch.encode([0, 1], [0, 0]).measure([0])


# ------------------------------------------------------------- Alice and Bob
class TestAliceBob:
    def test_alice_prepare(self):
        alice = Alice(1)
        batch = alice.prepare(100)
        assert len(batch) == 100
        assert alice.bits.shape == alice.bases.shape == (100,)
        assert np.array_equal(alice.announce_bases(), alice.bases)

    def test_alice_getters_return_copies(self):
        alice = Alice(1)
        alice.prepare(10)
        before_bases, before_bits = alice.bases.copy(), alice.bits.copy()
        alice.bases[:] = 1 - before_bases  # mutate the returned copies
        alice.bits[:] = 1 - before_bits
        alice.announce_bases()[:] = 1 - before_bases
        assert np.array_equal(alice.bases, before_bases)
        assert np.array_equal(alice.bits, before_bits)

    def test_alice_requires_prepare(self):
        with pytest.raises(RuntimeError):
            Alice().announce_bases()
        with pytest.raises(RuntimeError):
            Alice().reveal_bits([0])

    def test_bob_requires_measure(self):
        with pytest.raises(RuntimeError):
            Bob().announce_bases()

    def test_bob_measure_with_fixed_bases(self):
        alice = Alice(1)
        batch = alice.prepare_with([0, 1, 0, 1], [0, 0, 1, 1])
        bob = Bob(2)
        res = bob.measure(batch, bases=[0, 0, 1, 1])
        assert res.tolist() == [0, 1, 0, 1]
        assert np.array_equal(bob.results, res)
        assert bob.announce_bases().tolist() == [0, 0, 1, 1]

    def test_bob_bad_bases_length(self):
        batch = Alice(1).prepare(5)
        with pytest.raises(ValueError):
            Bob().measure(batch, bases=[0, 1])

    def test_reveal_bits(self):
        alice = Alice(1)
        batch = alice.prepare_with([1, 0, 1, 1], [0, 0, 0, 0])
        bob = Bob(1)
        bob.measure(batch, bases=[0, 0, 0, 0])
        assert alice.reveal_bits([0, 2]).tolist() == [1, 1]
        assert bob.reveal_bits([1, 3]).tolist() == [0, 1]


# ------------------------------------------------------------------- sifting
class TestSifting:
    def test_sift_handcrafted(self):
        res = sift(
            alice_bases=[0, 1, 0, 1, 1],
            bob_bases=[0, 0, 1, 1, 1],
            alice_bits=[1, 0, 1, 1, 0],
            bob_bits=[1, 1, 0, 1, 0],
        )
        assert res.indices.tolist() == [0, 3, 4]
        assert res.alice_bits.tolist() == [1, 1, 0]
        assert res.bob_bits.tolist() == [1, 1, 0]
        assert res.matching_mask.tolist() == [True, False, False, True, True]
        assert len(res) == 3
        assert res.sifting_ratio == pytest.approx(0.6)

    def test_sift_length_mismatch(self):
        with pytest.raises(ValueError):
            sift([0, 1], [0], [0, 1], [0, 1])

    def test_sift_empty(self):
        res = sift([], [], [], [])
        assert len(res) == 0
        assert res.sifting_ratio == 0.0

    def test_split_sample_partition(self):
        sample, key = split_sample(1000, 0.1, 5)
        assert sample.size == 100 and key.size == 900
        assert np.array_equal(np.sort(np.concatenate([sample, key])), np.arange(1000))
        assert np.all(np.diff(sample) > 0) and np.all(np.diff(key) > 0)

    @pytest.mark.parametrize("frac, k", [(0.0, 0), (1.0, 50)])
    def test_split_sample_extremes(self, frac, k):
        sample, key = split_sample(50, frac, 1)
        assert sample.size == k and key.size == 50 - k

    def test_split_sample_validation(self):
        with pytest.raises(ValueError):
            split_sample(10, 1.5)
        with pytest.raises(ValueError):
            split_sample(-1, 0.1)

    def test_split_sample_empty(self):
        sample, key = split_sample(0, 0.5)
        assert sample.size == 0 and key.size == 0


# ------------------------------------------------------------------ protocol
class TestProtocol:
    def test_ideal_channel_has_no_errors(self):
        res = BB84Protocol(4000, sample_fraction=0.2, rng=11).run()
        assert np.array_equal(res.sift.alice_bits, res.sift.bob_bits)
        assert np.array_equal(res.alice_key, res.bob_key)
        assert np.array_equal(res.alice_sample_bits, res.bob_sample_bits)

    def test_sifting_ratio_near_half(self):
        res = BB84Protocol(20000, rng=4).run()
        assert abs(res.sifting_ratio - 0.5) < 0.02

    def test_sizes_are_consistent(self):
        res = BB84Protocol(2000, sample_fraction=0.25, rng=2).run()
        assert res.sample_indices.size + res.key_indices.size == res.sifted_length
        assert res.key_length == res.key_indices.size
        assert res.sample_indices.size == round(res.sifted_length * 0.25)
        # sifted positions really are the ones where bases matched
        assert np.array_equal(
            res.alice_bases[res.sift.indices], res.bob_bases[res.sift.indices]
        )

    def test_seed_reproducibility(self):
        a = BB84Protocol(500, rng=99).run()
        b = BB84Protocol(500, rng=99).run()
        c = BB84Protocol(500, rng=100).run()
        assert np.array_equal(a.alice_key, b.alice_key)
        assert np.array_equal(a.bob_bases, b.bob_bases)
        assert not np.array_equal(a.alice_bits, c.alice_bits)

    def test_rerun_gives_fresh_exchange(self):
        proto = BB84Protocol(500, rng=1)
        assert not np.array_equal(proto.run().alice_bits, proto.run().alice_bits)

    def test_transmit_hook_bit_flip_only_hits_rectilinear(self):
        # Pauli-X on every qubit flips |0>/|1> but leaves |+>/|-> unchanged
        # (up to a global phase), so only rectilinear-basis matches see errors.
        def flip_all(batch):
            return QubitBatch(batch.vectors[:, ::-1].copy())

        res = BB84Protocol(5000, rng=8, transmit=flip_all).run()
        errors = res.sift.alice_bits != res.sift.bob_bits
        rectilinear = res.alice_bases[res.sift.indices] == 0
        assert np.array_equal(errors, rectilinear)

    def test_transmit_hook_length_checked(self):
        proto = BB84Protocol(10, rng=1, transmit=lambda b: QubitBatch(b.vectors[:5]))
        with pytest.raises(ValueError):
            proto.run()

    @pytest.mark.parametrize(
        "kwargs, exc",
        [
            ({"num_qubits": 0}, ValueError),
            ({"num_qubits": -5}, ValueError),
            ({"num_qubits": 10.5}, TypeError),
            ({"num_qubits": 10, "sample_fraction": 1.2}, ValueError),
        ],
    )
    def test_invalid_args(self, kwargs, exc):
        with pytest.raises(exc):
            BB84Protocol(**kwargs)


# ------------------------------------------------- detection mask (Phase 2)
class TestDetection:
    def test_reception_validation(self):
        batch = QubitBatch.encode([0, 1, 0], [0, 0, 1])
        r = Reception(batch, [True, False, True])
        assert len(r) == 3 and r.num_detected == 2
        assert Reception.all_detected(batch).num_detected == 3
        with pytest.raises(ValueError):
            Reception(batch, [True, False])

    def test_sift_respects_detected_mask(self):
        res = sift(
            alice_bases=[0, 0, 1, 1],
            bob_bases=[0, 0, 1, 1],
            alice_bits=[1, 0, 1, 0],
            bob_bits=[1, 0, 1, 0],
            detected=[True, False, True, False],
        )
        assert res.indices.tolist() == [0, 2]
        assert res.total == 4 and res.num_detected == 2
        assert res.detection_rate == pytest.approx(0.5)
        assert res.sifting_ratio == pytest.approx(0.5)

    def test_sift_detected_length_checked(self):
        with pytest.raises(ValueError):
            sift([0, 1], [0, 1], [0, 1], [0, 1], detected=[True])

    def test_bob_measure_reception_zeroes_undetected(self):
        batch = QubitBatch.encode([1, 1, 1, 1], [0, 0, 0, 0])
        bob = Bob(1)
        res = bob.measure(Reception(batch, [True, False, True, False]), bases=[0, 0, 0, 0])
        assert res.tolist() == [1, 0, 1, 0]
        assert bob.detected.tolist() == [True, False, True, False]

    def test_bob_bare_batch_with_mask(self):
        batch = QubitBatch.encode([1, 1], [0, 0])
        bob = Bob(1)
        assert bob.measure(batch, bases=[0, 0], detected=[False, True]).tolist() == [0, 1]
        with pytest.raises(ValueError):
            bob.measure(Reception.all_detected(batch), detected=[True, True])

    def test_protocol_accepts_reception_from_hook(self):
        def drop_odd(batch):
            mask = np.arange(len(batch)) % 2 == 0
            return Reception(batch, mask)

        res = BB84Protocol(4000, rng=3, transmit=drop_odd).run()
        assert res.detection_rate == pytest.approx(0.5)
        assert np.all(res.sift.indices % 2 == 0)
        assert np.array_equal(res.alice_key, res.bob_key)

    def test_default_run_has_everything_detected(self):
        res = BB84Protocol(100, rng=1).run()
        assert res.detected.all() and res.detection_rate == 1.0
