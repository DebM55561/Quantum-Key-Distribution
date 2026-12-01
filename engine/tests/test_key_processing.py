"""Phase 5 tests: core/post_processing."""

import json
import math

import numpy as np
import pytest

from app.core.attacks import AttackManager, InterceptResendAttack
from app.core.bb84 import BB84Protocol
from app.core.post_processing import (
    CascadeErrorCorrector,
    KeyManager,
    KeyStatus,
    KeyStore,
    PrivacyAmplifier,
    final_key_length,
    generate_seed,
    toeplitz_hash,
    toeplitz_seed_length,
    verify_keys,
)
from app.core.quantum_channel import DepolarizingNoise, LossModel, QuantumChannel
from app.core.security import binary_entropy, validate_keys


def make_keys(n, qber, seed=0):
    rng = np.random.default_rng(seed)
    alice = rng.integers(0, 2, n, dtype=np.uint8)
    flips = (rng.random(n) < qber).astype(np.uint8)
    return alice, alice ^ flips


def bb84(n=40000, seed=1, eve=None, noise=None, loss=None, sample_fraction=0.1):
    channel = None
    if noise is not None or loss is not None:
        channel = QuantumChannel(loss=loss, noise=noise, rng=seed + 500)
    manager = AttackManager([eve] if eve is not None else [], channel=channel)
    return BB84Protocol(n, sample_fraction=sample_fraction, rng=seed, transmit=manager).run()


# ------------------------------------------------------------------- cascade
class TestCascade:
    def test_parameter_validation(self):
        with pytest.raises(ValueError):
            CascadeErrorCorrector(passes=0)
        with pytest.raises(ValueError):
            CascadeErrorCorrector(initial_block_size=0)
        with pytest.raises(ValueError):
            CascadeErrorCorrector(qber_floor=0.0)

    def test_input_validation(self):
        c = CascadeErrorCorrector(rng=1)
        with pytest.raises(ValueError):
            c.correct([0, 1], [0], 0.05)
        with pytest.raises(ValueError):
            c.correct([0, 1], [0, 1], 1.5)
        with pytest.raises(ValueError):
            c.correct([0, 2], [0, 1], 0.05)

    def test_empty_keys(self):
        res = CascadeErrorCorrector(rng=1).correct([], [], 0.05)
        assert res.key_length == 0 and res.leaked_bits == 0 and res.success and res.passes == 0

    def test_first_block_size(self):
        c = CascadeErrorCorrector()
        assert c.first_block_size(10000, 0.05) == math.ceil(0.73 / 0.05)
        assert c.first_block_size(10000, 0.0) == math.ceil(0.73 / 0.005)  # floored
        assert c.first_block_size(50, 0.001) == 50  # never larger than the key
        assert CascadeErrorCorrector(initial_block_size=33).first_block_size(1000, 0.05) == 33

    def test_block_sizes_double_each_pass(self):
        a, b = make_keys(5000, 0.05)
        res = CascadeErrorCorrector(rng=1).correct(a, b, 0.05)
        k = math.ceil(0.73 / 0.05)
        assert res.block_sizes == (k, 2 * k, 4 * k, 8 * k)

    def test_identical_keys_cost_only_block_parities(self):
        a, _ = make_keys(2000, 0.0)
        res = CascadeErrorCorrector(rng=1).correct(a, a, 0.01)
        expected = sum(math.ceil(2000 / k) for k in res.block_sizes)
        assert res.leaked_bits == expected
        assert res.bit_flips == 0 and res.success and res.reconciliation_efficiency is None

    def test_single_error_leak_accounting(self):
        a = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.uint8)
        b = a.copy()
        b[3] ^= 1
        res = CascadeErrorCorrector(passes=1, initial_block_size=8).correct(a, b, 0.1)
        # one block parity + log2(8) = 3 binary-search steps
        assert res.leaked_bits == 1 + 3
        assert res.bit_flips == 1 and res.success and np.array_equal(res.corrected_key, a)

    def test_inputs_are_not_modified(self):
        a, b = make_keys(3000, 0.05)
        a0, b0 = a.copy(), b.copy()
        res = CascadeErrorCorrector(rng=1).correct(a, b, 0.05)
        assert np.array_equal(a, a0) and np.array_equal(b, b0)
        assert res.corrected_key is not b

    @pytest.mark.parametrize("qber", [0.01, 0.03, 0.05, 0.08, 0.11])
    def test_corrects_all_errors_efficiently(self, qber):
        a, b = make_keys(20000, qber, seed=3)
        res = CascadeErrorCorrector(rng=4).correct(a, b, qber)
        assert res.initial_errors > 0
        assert res.success and np.array_equal(res.corrected_key, a)
        assert 1.0 <= res.reconciliation_efficiency < 1.5

    def test_leakage_never_beats_shannon_limit(self):
        a, b = make_keys(20000, 0.05, seed=5)
        res = CascadeErrorCorrector(rng=6).correct(a, b, 0.05)
        shannon = 20000 * binary_entropy(res.initial_errors / 20000)
        assert res.leaked_bits >= shannon

    def test_more_errors_leak_more(self):
        leaks = []
        for q in (0.01, 0.05, 0.10):
            a, b = make_keys(10000, q, seed=7)
            leaks.append(CascadeErrorCorrector(rng=8).correct(a, b, q).leaked_bits)
        assert leaks[0] < leaks[1] < leaks[2]

    def test_reproducible_with_seed(self):
        a, b = make_keys(5000, 0.06)
        r1 = CascadeErrorCorrector(rng=9).correct(a, b, 0.06)
        r2 = CascadeErrorCorrector(rng=9).correct(a, b, 0.06)
        assert r1.leaked_bits == r2.leaked_bits and np.array_equal(r1.corrected_key, r2.corrected_key)

    def test_underestimated_qber_still_converges(self):
        a, b = make_keys(10000, 0.08, seed=10)
        res = CascadeErrorCorrector(rng=11).correct(a, b, 0.01)  # blocks sized for 1%
        assert res.success

    def test_weak_configuration_can_leave_errors(self):
        a, b = make_keys(20000, 0.08, seed=12)
        res = CascadeErrorCorrector(passes=1, initial_block_size=4, rng=13).correct(a, b, 0.08)
        assert not res.success and 0 < res.residual_errors < res.initial_errors


class TestVerification:
    def test_verify_keys(self):
        a, _ = make_keys(500, 0)
        wrong = a.copy()
        wrong[7] ^= 1
        assert verify_keys(a, a) and not verify_keys(a, wrong)
        assert verify_keys(a, a, tag_bits=8)

    def test_tag_bits_validation(self):
        for bad in (0, 3, 7, 260):
            with pytest.raises(ValueError):
                verify_keys([0], [0], tag_bits=bad)


# ------------------------------------------------------- privacy amplification
class TestFinalKeyLength:
    def test_matches_formula(self):
        n, e, leak, eps = 100000, 0.05, 12000, 1e-9
        expected = math.floor(n * (1 - binary_entropy(e)) - leak - 2 * math.log2(1 / eps))
        assert final_key_length(n, e, leak, eps) == expected

    def test_zero_error_keeps_everything_but_overheads(self):
        assert final_key_length(1000, 0.0, 100, 1e-9) == math.floor(1000 - 100 - 2 * math.log2(1e9))

    def test_never_negative_and_zero_at_high_qber(self):
        assert final_key_length(100, 0.05, 50) == 0
        assert final_key_length(10**6, 0.5, 0) == 0
        assert final_key_length(10**6, 0.9, 0) == 0
        assert final_key_length(0, 0.0, 0) == 0

    def test_monotonicity(self):
        assert final_key_length(10**5, 0.02, 0) > final_key_length(10**5, 0.06, 0)
        assert final_key_length(10**5, 0.05, 1000) > final_key_length(10**5, 0.05, 5000)
        assert final_key_length(10**5, 0.05, 0, 1e-3) > final_key_length(10**5, 0.05, 0, 1e-12)

    def test_validation(self):
        for args in [(-1, 0.1, 0), (10, 0.1, -1), (10, 1.5, 0), (10, 0.1, 0, 0.0), (10, 0.1, 0, 1.0)]:
            with pytest.raises(ValueError):
                final_key_length(*args)


class TestToeplitz:
    @staticmethod
    def direct(key, seed, ell):
        n = len(key)
        idx = np.arange(ell)[:, None] - np.arange(n)[None, :] + n - 1
        return ((seed[idx].astype(np.int64) @ key.astype(np.int64)) & 1).astype(np.uint8)

    @pytest.mark.parametrize("n, ell", [(1, 1), (10, 4), (37, 20), (64, 64), (200, 3), (300, 150), (1023, 511)])
    def test_matches_explicit_matrix(self, n, ell):
        rng = np.random.default_rng(n * 1000 + ell)
        key = rng.integers(0, 2, n, dtype=np.uint8)
        seed = generate_seed(n, ell, rng)
        assert np.array_equal(toeplitz_hash(key, seed, ell), self.direct(key, seed, ell))

    def test_matches_explicit_matrix_large(self):
        rng = np.random.default_rng(1)
        n, ell = 3000, 1500
        key = rng.integers(0, 2, n, dtype=np.uint8)
        seed = generate_seed(n, ell, rng)
        assert np.array_equal(toeplitz_hash(key, seed, ell), self.direct(key, seed, ell))

    def test_fft_is_exact_at_scale(self):
        # a hash of a mostly-zero key can be checked by hand: only the set bits contribute
        n, ell = 200000, 100000
        rng = np.random.default_rng(2)
        key = np.zeros(n, dtype=np.uint8)
        positions = rng.choice(n, 5, replace=False)
        key[positions] = 1
        seed = generate_seed(n, ell, rng)
        expected = np.zeros(ell, dtype=np.uint8)
        for j in positions:
            expected ^= seed[np.arange(ell) - j + n - 1]
        assert np.array_equal(toeplitz_hash(key, seed, ell), expected)

    def test_is_linear_over_gf2(self):
        rng = np.random.default_rng(3)
        n, ell = 500, 200
        x = rng.integers(0, 2, n, dtype=np.uint8)
        y = rng.integers(0, 2, n, dtype=np.uint8)
        s = generate_seed(n, ell, rng)
        assert np.array_equal(toeplitz_hash(x ^ y, s, ell), toeplitz_hash(x, s, ell) ^ toeplitz_hash(y, s, ell))

    def test_edge_cases_and_validation(self):
        assert toeplitz_hash([0, 1, 1], [0, 1], 0).size == 0  # seed contract is n + ell - 1 bits
        assert toeplitz_hash([], [], 0).size == 0
        with pytest.raises(ValueError):
            toeplitz_hash([0, 1, 1], [], 0)
        with pytest.raises(ValueError):
            toeplitz_hash([0, 1], [0, 1], 3)  # longer than the key
        with pytest.raises(ValueError):
            toeplitz_hash([0, 1, 1], [0, 1], 2)  # seed needs 4 bits
        with pytest.raises(ValueError):
            toeplitz_hash([0, 1], [0], -1)
        assert toeplitz_seed_length(10, 4) == 13 and toeplitz_seed_length(0, 0) == 0

    def test_output_is_balanced_and_key_sensitive(self):
        rng = np.random.default_rng(4)
        n, ell = 4000, 2000
        x = rng.integers(0, 2, n, dtype=np.uint8)
        s = generate_seed(n, ell, rng)
        out = toeplitz_hash(x, s, ell)
        assert abs(out.mean() - 0.5) < 0.04
        x2 = x.copy()
        x2[123] ^= 1
        diff = (toeplitz_hash(x2, s, ell) != out).mean()
        assert 0.4 < diff < 0.6  # one flipped input bit changes about half the output


class TestAmplifier:
    def test_amplify_draws_seed_and_is_repeatable_with_it(self):
        a, _ = make_keys(1000, 0)
        amp = PrivacyAmplifier(rng=1)
        res = amp.amplify(a, 400)
        assert res.output_length == 400 and res.input_length == 1000
        assert res.seed.size == toeplitz_seed_length(1000, 400)
        assert res.compression_ratio == pytest.approx(0.4)
        again = amp.amplify(a, 400, seed=res.seed)
        assert np.array_equal(again.final_key, res.final_key)
        assert np.array_equal(toeplitz_hash(a, res.seed, 400), res.final_key)

    def test_fresh_seeds_give_different_keys(self):
        a, _ = make_keys(1000, 0)
        amp = PrivacyAmplifier(rng=2)
        assert not np.array_equal(amp.amplify(a, 128).final_key, amp.amplify(a, 128).final_key)

    def test_zero_length(self):
        a, _ = make_keys(100, 0)
        res = PrivacyAmplifier(rng=1).amplify(a, 0)
        assert res.output_length == 0


# ---------------------------------------------------------------- key manager
class TestKeyStore:
    def test_store_operations(self):
        m = KeyManager(rng=1)
        res = m.process(bb84(n=20000))
        assert res.success
        store = m.store
        assert res.key_id in store and len(store) == 1 and store.ids() == [res.key_id]
        assert store.get(res.key_id) is res
        store.remove(res.key_id)
        assert len(store) == 0
        store.remove("missing")  # silently ignored
        with pytest.raises(KeyError):
            store.get(res.key_id)

    def test_put_requires_id(self):
        failed = KeyManager(rng=1).process(bb84(n=300))
        with pytest.raises(ValueError):
            KeyStore().put(failed)

    def test_shared_store(self):
        store = KeyStore()
        KeyManager(store=store, rng=1).process(bb84(n=20000, seed=1))
        KeyManager(store=store, rng=2).process(bb84(n=20000, seed=2))
        assert len(store) == 2


class TestKeyManager:
    def test_parameter_validation(self):
        with pytest.raises(ValueError):
            KeyManager(epsilon=0)
        with pytest.raises(ValueError):
            KeyManager(min_final_key_length=0)
        with pytest.raises(ValueError):
            KeyManager(verification_bits=10)

    def test_ideal_channel_produces_matching_secret_key(self):
        result = bb84(n=20000)
        res = KeyManager(rng=1).process(result)
        assert res.status is KeyStatus.SUCCESS and res.success
        assert np.array_equal(res.alice_key, res.bob_key) and res.final_length > 0
        assert res.verification_passed and res.reconciliation.success
        assert res.security.secure and not res.security.eavesdropping_suspected
        assert res.final_length == final_key_length(
            res.raw_key_length, res.security.estimate.upper_bound, res.leaked_bits
        )
        assert res.leaked_bits == res.reconciliation.leaked_bits + 64
        assert 0 < res.secret_key_rate < 0.5
        assert res.raw_key_length == result.key_length

    def test_final_key_is_random_looking(self):
        res = KeyManager(rng=1).process(bb84(n=60000))
        assert res.final_length >= 100
        assert validate_keys(res.alice_key, res.bob_key, min_length=100).valid

    def test_final_key_is_the_hash_of_the_raw_key(self):
        result = bb84(n=20000)
        res = KeyManager(rng=1).process(result)
        assert np.array_equal(toeplitz_hash(result.alice_key, res.seed, res.final_length), res.alice_key)

    def test_noisy_channel_succeeds_with_shorter_key(self):
        clean = KeyManager(rng=1).process(bb84(n=60000))
        noisy_result = bb84(n=60000, noise=DepolarizingNoise.from_qber(0.05))
        noisy = KeyManager(rng=1).process(noisy_result)
        assert noisy.success and np.array_equal(noisy.alice_key, noisy.bob_key)
        assert noisy.reconciliation.initial_errors > 0
        assert noisy.final_length < clean.final_length
        assert noisy.final_length < noisy.raw_key_length * (1 - binary_entropy(noisy.security.estimate.qber))

    def test_full_intercept_resend_is_aborted(self):
        res = KeyManager(rng=1).process(bb84(eve=InterceptResendAttack(1.0, rng=2)))
        assert res.status is KeyStatus.INSECURE_CHANNEL and not res.success
        assert res.final_length == 0 and res.security.should_abort
        assert res.reconciliation is None and res.key_id is None

    def test_failed_runs_are_not_stored(self):
        m = KeyManager(rng=1)
        m.process(bb84(eve=InterceptResendAttack(1.0, rng=2)))
        assert len(m.store) == 0

    def test_weak_eve_gives_a_key_but_is_flagged(self):
        res = KeyManager(rng=1).process(bb84(n=60000, eve=InterceptResendAttack(0.2, rng=3)))
        assert res.success and res.security.eavesdropping_suspected
        assert res.security.estimate.qber == pytest.approx(0.05, abs=0.02)

    def test_small_run_is_insufficient_sample(self):
        res = KeyManager(rng=1).process(bb84(n=300))
        assert res.status is KeyStatus.INSUFFICIENT_SAMPLE and res.security is not None

    def test_no_detections_means_no_sample(self):
        result = bb84(n=200, loss=LossModel(transmittance=0.0))
        res = KeyManager(rng=1).process(result)
        assert res.status is KeyStatus.INSUFFICIENT_SAMPLE and res.security is None

    def test_no_secret_key_when_too_short(self):
        res = KeyManager(min_final_key_length=10**6, rng=1).process(bb84(n=20000))
        assert res.status is KeyStatus.NO_SECRET_KEY and res.verification_passed is True
        assert res.final_length == 0 and res.key_id is None

    def test_reconciliation_failure_is_reported(self):
        weak = CascadeErrorCorrector(passes=1, initial_block_size=4, rng=1)
        result = bb84(n=60000, noise=DepolarizingNoise.from_qber(0.06))
        res = KeyManager(corrector=weak, rng=1).process(result)
        assert res.status is KeyStatus.RECONCILIATION_FAILED
        assert res.verification_passed is False and res.reconciliation.residual_errors > 0
        assert res.leaked_bits == res.reconciliation.leaked_bits + 64 and res.key_id is None

    def test_lookup_by_id(self):
        m = KeyManager(rng=1)
        res = m.process(bb84(n=20000))
        assert m.get_key(res.key_id) is res
        with pytest.raises(KeyError):
            m.get_key("nope")

    def test_reproducible(self):
        def run():
            return KeyManager(rng=5).process(bb84(n=20000, seed=3))

        a, b = run(), run()
        assert np.array_equal(a.alice_key, b.alice_key) and np.array_equal(a.seed, b.seed)
        assert a.key_id != b.key_id  # ids are random per run

    def test_to_dict_summary_hides_key_by_default(self):
        res = KeyManager(rng=1).process(bb84(n=20000))
        d = json.loads(json.dumps(res.to_dict()))
        assert d["success"] and d["status"] == "success" and "key" not in d
        assert d["final_key_length"] == res.final_length and d["key_id"] == res.key_id
        assert d["reconciliation"]["passes"] == 4 and d["security"]["status"] == "secure"
        assert len(d["seed"]) == res.seed.size
        full = res.to_dict(include_key=True)
        assert len(full["key"]) == res.final_length and set(full["key"]) <= {"0", "1"}

    def test_to_dict_for_failures(self):
        d = json.loads(json.dumps(KeyManager(rng=1).process(bb84(eve=InterceptResendAttack(1.0, rng=2))).to_dict()))
        assert d["status"] == "insecure_channel" and d["reconciliation"] is None and d["seed"] is None
        assert d["security"]["should_abort"] is True
