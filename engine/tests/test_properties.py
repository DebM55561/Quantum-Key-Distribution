"""Property-based tests: invariants that must hold for *any* input, not just chosen examples."""

import math

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from app.core.bb84 import BB84Protocol, QubitBatch, sift, split_sample
from app.core.encryption import (
    AESEngine,
    DecryptionError,
    EncryptedMessage,
    b64_decode,
    b64_encode,
    bits_to_bytes,
    bytes_to_bits,
    derive_key,
)
from app.core.post_processing import (
    CascadeErrorCorrector,
    KeyManager,
    final_key_length,
    generate_seed,
    toeplitz_hash,
)
from app.core.quantum_channel import (
    DepolarizingNoise,
    LossModel,
    MisalignmentNoise,
    PauliNoise,
    QuantumChannel,
)
from app.core.security import SecurityAnalyzer, SecurityStatus, secret_key_fraction, wilson_interval
from app.utils.helpers import array_to_bitstring, bitstring_to_array


def bits(min_size=0, max_size=200):
    return hnp.arrays(np.uint8, st.integers(min_size, max_size), elements=st.integers(0, 1))


def bits_of(n):
    return hnp.arrays(np.uint8, n, elements=st.integers(0, 1))


# ---------------------------------------------------------------- bb84 core
class TestSiftingProperties:
    @given(st.data(), st.integers(0, 150))
    def test_sift_keeps_exactly_detected_matching_positions(self, data, n):
        a_bases, b_bases, a_bits, b_bits = (data.draw(bits_of(n)) for _ in range(4))
        detected = data.draw(hnp.arrays(np.bool_, n))
        res = sift(a_bases, b_bases, a_bits, b_bits, detected=detected)
        expected = np.flatnonzero((a_bases == b_bases) & detected)
        assert np.array_equal(res.indices, expected)
        assert np.array_equal(res.alice_bits, a_bits[expected])
        assert np.array_equal(res.bob_bits, b_bits[expected])
        assert res.num_detected == detected.sum() and len(res) <= res.num_detected <= n
        assert res.matching_mask.sum() == len(res)

    @given(st.integers(0, 500), st.floats(0.0, 1.0), st.integers(0, 2**32))
    def test_split_sample_is_a_partition(self, n, fraction, seed):
        sample, key = split_sample(n, fraction, seed)
        assert sample.size == min(n, round(n * fraction))
        assert np.array_equal(np.sort(np.concatenate([sample, key])), np.arange(n))
        assert np.all(np.diff(sample) > 0) and np.all(np.diff(key) > 0)


class TestQuantumProperties:
    @given(st.data(), st.integers(0, 120), st.integers(0, 2**32))
    def test_matching_basis_measurement_recovers_the_bit(self, data, n, seed):
        b, bases = data.draw(bits_of(n)), data.draw(bits_of(n))
        batch = QubitBatch.encode(b, bases)
        assert np.allclose(np.linalg.norm(batch.vectors, axis=1), 1.0)
        assert np.array_equal(batch.measure(bases, seed), b)

    @given(st.data(), st.integers(1, 120))
    def test_conjugate_basis_outcome_is_always_a_fair_coin(self, data, n):
        b, bases = data.draw(bits_of(n)), data.draw(bits_of(n))
        batch = QubitBatch.encode(b, bases)
        assert np.allclose(batch.probability_zero(1 - bases), 0.5)
        assert set(np.unique(batch.probability_zero(bases))) <= {0.0, 1.0}

    @given(st.data(), st.integers(1, 80), st.floats(0, 1), st.floats(0, 1), st.floats(0, 1), st.integers(0, 2**32))
    def test_pauli_noise_preserves_normalization(self, data, n, a, b, c, seed):
        total = max(1.0, a + b + c)
        noise = PauliNoise(a / total, b / total, c / total)
        batch = QubitBatch.encode(data.draw(bits_of(n)), data.draw(bits_of(n)))
        out = noise.apply(batch, seed)
        assert len(out) == n and np.allclose(np.linalg.norm(out.vectors, axis=1), 1.0)

    @given(st.data(), st.integers(1, 60), st.floats(-math.pi, math.pi))
    def test_misalignment_flips_every_state_with_probability_sin_squared(self, data, n, angle):
        sent_bits, bases = data.draw(bits_of(n)), data.draw(bits_of(n))
        noise = MisalignmentNoise(angle)
        out = noise.apply(QubitBatch.encode(sent_bits, bases))
        assert np.allclose(np.linalg.norm(out.vectors, axis=1), 1.0)
        p0 = out.probability_zero(bases)  # measured in the basis it was prepared in
        p_wrong = np.where(sent_bits == 0, 1.0 - p0, p0)
        assert np.allclose(p_wrong, math.sin(angle) ** 2, atol=1e-9)  # in both bases alike
        assert noise.expected_qber == pytest.approx(math.sin(angle) ** 2)

    @given(st.floats(0, 1))
    def test_depolarizing_qber_roundtrip(self, p):
        assert DepolarizingNoise(p).expected_qber == pytest.approx(p / 2)


class TestProtocolProperties:
    @settings(max_examples=40)
    @given(
        n=st.integers(1, 600),
        fraction=st.floats(0, 1),
        seed=st.integers(0, 2**32),
        fiber=st.floats(0, 60),
        p_noise=st.floats(0, 0.5),
    )
    def test_run_invariants(self, n, fraction, seed, fiber, p_noise):
        channel = QuantumChannel.from_fiber(fiber, noise=DepolarizingNoise(p_noise), rng=seed + 1)
        res = BB84Protocol(n, sample_fraction=fraction, rng=seed, transmit=channel).run()
        idx = res.sift.indices
        assert res.detected[idx].all() and (res.alice_bases[idx] == res.bob_bases[idx]).all()
        assert np.array_equal(res.sift.alice_bits, res.alice_bits[idx])
        assert np.array_equal(res.sift.bob_bits, res.bob_bits[idx])
        assert res.sample_indices.size + res.key_indices.size == len(res.sift)
        assert res.alice_key.size == res.bob_key.size == res.key_length
        assert 0.0 <= res.detection_rate <= 1.0 and 0.0 <= res.sifting_ratio <= res.detection_rate
        assert res.bob_bits[~res.detected].sum() == 0  # no click, no result

    @settings(max_examples=40)
    @given(n=st.integers(1, 800), seed=st.integers(0, 2**32))
    def test_ideal_channel_never_produces_errors(self, n, seed):
        res = BB84Protocol(n, rng=seed).run()
        assert np.array_equal(res.sift.alice_bits, res.sift.bob_bits)
        assert res.detected.all()

    @settings(max_examples=25)
    @given(n=st.integers(1, 400), seed=st.integers(0, 2**32), total_loss=st.booleans())
    def test_lossy_channels_never_keep_undetected_slots(self, n, seed, total_loss):
        loss = LossModel(transmittance=0.0 if total_loss else 0.3, dark_count_prob=0.05)
        res = BB84Protocol(n, rng=seed, transmit=QuantumChannel(loss=loss, rng=seed)).run()
        assert res.detected[res.sift.indices].all()


# -------------------------------------------------------------------- cascade
class TestCascadeProperties:
    @given(st.data(), st.integers(1, 300))
    def test_a_single_error_is_always_found_in_one_block(self, data, n):
        alice = data.draw(bits_of(n))
        pos = data.draw(st.integers(0, n - 1))
        bob = alice.copy()
        bob[pos] ^= 1
        res = CascadeErrorCorrector(passes=1, initial_block_size=n).correct(alice, bob, 0.01)
        assert res.success and res.bit_flips == 1 and np.array_equal(res.corrected_key, alice)
        # one block parity, then at most ceil(log2 n) binary-search steps
        assert 1 <= res.leaked_bits <= 1 + math.ceil(math.log2(n))

    @given(st.data(), st.integers(1, 400), st.integers(0, 2**32))
    def test_at_most_one_error_is_always_corrected_by_default_cascade(self, data, n, seed):
        alice = data.draw(bits_of(n))
        bob = alice.copy()
        if data.draw(st.booleans()):
            bob[data.draw(st.integers(0, n - 1))] ^= 1
        res = CascadeErrorCorrector(rng=seed).correct(alice, bob, 0.02)
        assert res.success and np.array_equal(res.corrected_key, alice)

    @given(st.data(), st.integers(1, 300), st.floats(0.0, 0.5), st.integers(0, 2**32))
    def test_bookkeeping_is_consistent_for_any_error_pattern(self, data, n, qber, seed):
        alice, bob = data.draw(bits_of(n)), data.draw(bits_of(n))
        a0, b0 = alice.copy(), bob.copy()
        res = CascadeErrorCorrector(rng=seed).correct(alice, bob, qber)
        assert np.array_equal(alice, a0) and np.array_equal(bob, b0)  # inputs untouched
        assert res.key_length == n and res.initial_errors == int(np.count_nonzero(a0 != b0))
        assert res.residual_errors == int(np.count_nonzero(res.corrected_key != a0))
        assert res.success == (res.residual_errors == 0)
        first_blocks = math.ceil(n / res.block_sizes[0])
        assert res.leaked_bits >= first_blocks  # at least Alice's first-pass parities
        if res.initial_errors == 0:
            assert res.bit_flips == 0 and np.array_equal(res.corrected_key, b0)


# ------------------------------------------------------------ privacy amplification
class TestPrivacyAmplificationProperties:
    @given(st.data(), st.integers(1, 70))
    def test_toeplitz_hash_is_linear_and_matches_the_matrix(self, data, n):
        ell = data.draw(st.integers(0, n))
        x, y = data.draw(bits_of(n)), data.draw(bits_of(n))
        seed = data.draw(bits_of(n + ell - 1 if n + ell > 0 else 0))
        hx, hy = toeplitz_hash(x, seed, ell), toeplitz_hash(y, seed, ell)
        assert np.array_equal(toeplitz_hash(x ^ y, seed, ell), hx ^ hy)
        assert np.array_equal(toeplitz_hash(np.zeros(n, dtype=np.uint8), seed, ell), np.zeros(ell, dtype=np.uint8))
        if ell:
            idx = np.arange(ell)[:, None] - np.arange(n)[None, :] + n - 1
            direct = (seed[idx].astype(np.int64) @ x.astype(np.int64)) & 1
            assert np.array_equal(hx, direct.astype(np.uint8))

    @given(st.integers(1, 200), st.integers(0, 2**32))
    def test_hash_output_length_and_determinism(self, n, seed):
        ell = max(0, n // 2)
        key = np.random.default_rng(seed).integers(0, 2, n, dtype=np.uint8)
        s = generate_seed(n, ell, seed)
        out = toeplitz_hash(key, s, ell)
        assert out.size == ell and set(np.unique(out)) <= {0, 1}
        assert np.array_equal(out, toeplitz_hash(key, s, ell))

    @given(
        n=st.integers(0, 10**6),
        e1=st.floats(0, 0.5),
        e2=st.floats(0, 0.5),
        l1=st.integers(0, 10**5),
        l2=st.integers(0, 10**5),
        eps=st.floats(1e-15, 0.5),
    )
    def test_final_key_length_is_bounded_and_monotone(self, n, e1, e2, l1, l2, eps):
        lo_e, hi_e, lo_l, hi_l = min(e1, e2), max(e1, e2), min(l1, l2), max(l1, l2)
        best = final_key_length(n, lo_e, lo_l, eps)
        worst = final_key_length(n, hi_e, hi_l, eps)
        assert 0 <= worst <= best <= n


# ----------------------------------------------------------------- security
class TestSecurityProperties:
    @given(
        size=st.integers(1, 3000),
        frac=st.floats(0, 1),
        threshold=st.floats(0.01, 0.49),
        confidence=st.floats(0.5, 0.9999),
        baseline=st.floats(0, 0.2),
    )
    def test_decision_is_consistent_with_the_bounds(self, size, frac, threshold, confidence, baseline):
        errors = round(size * frac)
        alice = np.zeros(size, dtype=np.uint8)
        bob = alice.copy()
        bob[:errors] = 1
        rep = SecurityAnalyzer(threshold, confidence, baseline).analyze_sample(alice, bob)
        e = rep.estimate
        assert 0.0 <= e.ci_low <= e.qber <= e.ci_high <= 1.0 and e.qber <= e.upper_bound <= 1.0
        if rep.status is SecurityStatus.SECURE:
            assert e.upper_bound <= threshold
        elif rep.status is SecurityStatus.INSECURE:
            assert e.qber > threshold
        else:
            assert e.qber <= threshold < e.upper_bound
        assert 0.0 <= rep.estimated_interception_fraction <= 1.0
        assert 0.0 <= rep.conservative_secret_key_fraction <= rep.secret_key_fraction <= 1.0
        if rep.eavesdropping_suspected:
            assert e.ci_low > baseline

    @given(st.integers(1, 5000), st.floats(0, 1), st.floats(0.5, 0.9999))
    def test_wilson_interval_brackets_the_estimate(self, n, frac, confidence):
        k = round(n * frac)
        low, high = wilson_interval(k, n, confidence)
        assert 0.0 <= low <= k / n <= high <= 1.0
        if k == 0:
            assert low == 0.0
        if k == n:
            assert high == 1.0

    @given(st.floats(0, 1))
    def test_secret_fraction_is_a_valid_fraction(self, q):
        assert 0.0 <= secret_key_fraction(q) <= 1.0

    @given(st.floats(0, 0.5), st.floats(0, 0.5))
    def test_secret_fraction_never_increases_with_qber(self, a, b):
        lo, hi = min(a, b), max(a, b)
        assert secret_key_fraction(lo) >= secret_key_fraction(hi)


# ------------------------------------------------------------------- crypto
class TestCryptoProperties:
    @given(bits(0, 300))
    def test_bits_bytes_roundtrip(self, b):
        assert np.array_equal(bytes_to_bits(bits_to_bytes(b), bit_length=b.size), b)

    @given(st.binary(max_size=300))
    def test_base64_roundtrip(self, data):
        assert b64_decode(b64_encode(data)) == data

    @given(st.binary(max_size=2000), st.binary(max_size=64), st.binary(min_size=32, max_size=32))
    def test_aes_roundtrip(self, plaintext, aad, key):
        engine = AESEngine(key)
        msg = engine.encrypt(plaintext, associated_data=aad)
        assert engine.decrypt(msg) == plaintext
        assert EncryptedMessage.from_dict(msg.to_dict()) == msg

    @given(st.data(), st.binary(max_size=200), st.binary(min_size=16, max_size=16))
    def test_any_single_bit_flip_is_detected(self, data, plaintext, key):
        engine = AESEngine(key)
        msg = engine.encrypt(plaintext, associated_data=b"aad")
        target = data.draw(st.sampled_from(["ciphertext", "nonce", "associated_data"]))
        raw = bytearray(getattr(msg, target))
        assume(len(raw) > 0)
        raw[data.draw(st.integers(0, len(raw) - 1))] ^= 1 << data.draw(st.integers(0, 7))
        forged = EncryptedMessage(
            nonce=bytes(raw) if target == "nonce" else msg.nonce,
            ciphertext=bytes(raw) if target == "ciphertext" else msg.ciphertext,
            associated_data=bytes(raw) if target == "associated_data" else msg.associated_data,
        )
        with pytest.raises(DecryptionError):
            engine.decrypt(forged)

    @given(st.data(), st.integers(128, 400), st.integers(1, 100))
    def test_derive_key_properties(self, data, n, length):
        key = data.draw(bits_of(n))
        salt = data.draw(st.binary(min_size=1, max_size=32))
        out = derive_key(key, length=length, salt=salt)
        assert len(out) == length and out == derive_key(key, length=length, salt=salt)
        flipped = key.copy()
        flipped[data.draw(st.integers(0, n - 1))] ^= 1
        assert derive_key(flipped, length=max(length, 16), salt=salt) != derive_key(key, length=max(length, 16), salt=salt)

    @given(bits(0, 300))
    def test_bitstring_roundtrip(self, b):
        assert np.array_equal(bitstring_to_array(array_to_bitstring(b)), b)


# ----------------------------------------------------- whole pipeline invariants
class TestKeyPipelineProperties:
    @settings(max_examples=12)
    @given(
        n=st.integers(15_000, 40_000),
        seed=st.integers(0, 2**32),
        p_noise=st.floats(0, 0.12),
        sample=st.floats(0.05, 0.4),
    )
    def test_a_successful_key_is_identical_on_both_sides(self, n, seed, p_noise, sample):
        channel = QuantumChannel(noise=DepolarizingNoise(p_noise), rng=seed + 1)
        result = BB84Protocol(n, sample_fraction=sample, rng=seed, transmit=channel).run()
        key = KeyManager(rng=seed + 2).process(result)
        if key.success:
            assert np.array_equal(key.alice_key, key.bob_key)
            assert 0 < key.final_length <= key.raw_key_length
            assert key.leaked_bits >= 64 and key.verification_passed
            assert key.final_length == final_key_length(
                key.raw_key_length, key.security.estimate.upper_bound, key.leaked_bits
            )
        else:
            assert key.final_length == 0 and key.key_id is None
