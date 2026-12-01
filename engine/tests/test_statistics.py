"""Statistical regression tests: the simulator must keep matching the theory, across many seeds.

These run many protocol executions, so they are marked ``slow``. Run them with ``pytest -m slow``;
the default CI job runs them too (see .github/workflows/ci.yml). All seeds are fixed, so a failure is
a real regression, not a flaky draw -- but the tolerances are set from the sampling distribution
(about 4-5 standard errors) so that a harmless change of RNG stream will not trip them.
"""

import numpy as np
import pytest

from app.core.attacks import AttackManager, InterceptResendAttack
from app.core.bb84 import BB84Protocol
from app.core.post_processing import CascadeErrorCorrector, KeyManager, final_key_length
from app.core.quantum_channel import DepolarizingNoise, LossModel, QuantumChannel
from app.core.security import SecurityAnalyzer, binary_entropy, validate_keys

pytestmark = pytest.mark.slow

SEEDS = range(40)


def ground_truth_qber(result):
    return float(np.mean(result.alice_key != result.bob_key)) if result.alice_key.size else 0.0


def sifted_error_rate(result):
    s = result.sift
    return float(np.mean(s.alice_bits != s.bob_bits))


def std_err(p, n):
    return np.sqrt(p * (1 - p) / n)


class TestQberAgainstTheory:
    @pytest.mark.parametrize("p", [0.01, 0.03, 0.08, 0.15])
    def test_depolarizing_noise_gives_half_p(self, p):
        rates, sizes = [], []
        for seed in SEEDS:
            channel = QuantumChannel(noise=DepolarizingNoise(p), rng=seed)
            result = BB84Protocol(20_000, rng=1000 + seed, transmit=channel).run()
            rates.append(sifted_error_rate(result))
            sizes.append(result.sift.matching_mask.sum())
        pooled = np.average(rates, weights=sizes)
        assert abs(pooled - p / 2) < 5 * std_err(p / 2, sum(sizes))

    @pytest.mark.parametrize("p", [0.25, 0.5, 1.0])
    def test_intercept_resend_gives_quarter_p(self, p):
        rates, sizes = [], []
        for seed in SEEDS:
            manager = AttackManager([InterceptResendAttack(p, rng=seed)])
            result = BB84Protocol(20_000, rng=1000 + seed, transmit=manager).run()
            rates.append(sifted_error_rate(result))
            sizes.append(len(result.sift.indices))
        pooled = np.average(rates, weights=sizes)
        assert abs(pooled - p / 4) < 5 * std_err(p / 4, sum(sizes))

    def test_two_eves_give_three_eighths(self):
        rates = []
        for seed in SEEDS:
            manager = AttackManager([InterceptResendAttack(1.0, rng=seed), InterceptResendAttack(1.0, rng=500 + seed)])
            rates.append(sifted_error_rate(BB84Protocol(20_000, rng=1000 + seed, transmit=manager).run()))
        assert abs(np.mean(rates) - 3 / 8) < 0.005

    def test_sampled_qber_is_unbiased_for_the_full_sifted_key_error_rate(self):
        diffs = []
        for seed in SEEDS:
            channel = QuantumChannel(noise=DepolarizingNoise(0.1), rng=seed)
            result = BB84Protocol(20_000, sample_fraction=0.1, rng=1000 + seed, transmit=channel).run()
            sampled = float(np.mean(result.alice_sample_bits != result.bob_sample_bits))
            diffs.append(sampled - ground_truth_qber(result))
        assert abs(np.mean(diffs)) < 0.004


class TestChannelStatistics:
    @pytest.mark.parametrize("km, eta", [(0, 1.0), (10, 0.9), (50, 0.5)])
    def test_detection_rate_matches_fiber_loss(self, km, eta):
        expected = 10 ** (-0.2 * km / 10) * eta
        total = hits = 0
        for seed in SEEDS:
            channel = QuantumChannel.from_fiber(km, detector_efficiency=eta, rng=seed)
            result = BB84Protocol(20_000, rng=1000 + seed, transmit=channel).run()
            total += result.detected.size
            hits += int(result.detected.sum())
        assert abs(hits / total - expected) <= 5 * std_err(expected, total) + 1e-12  # exact when expected is 1

    def test_basis_match_rate_is_one_half(self):
        matched = total = 0
        for seed in SEEDS:
            result = BB84Protocol(20_000, rng=seed).run()
            matched += len(result.sift.indices)
            total += result.sift.num_detected
        assert abs(matched / total - 0.5) < 5 * std_err(0.5, total)

    def test_dark_counts_alone_look_like_a_fully_random_key(self):
        """No signal reaches Bob; every detection is a dark count, so sifted bits agree only by chance."""
        rates = []
        for seed in SEEDS:
            channel = QuantumChannel(loss=LossModel(transmittance=0.0, dark_count_prob=0.2), rng=seed)
            result = BB84Protocol(20_000, rng=1000 + seed, transmit=channel).run()
            rates.append(sifted_error_rate(result))
        assert abs(np.mean(rates) - 0.5) < 0.01


class TestSecurityDecisions:
    def test_no_false_alarms_on_honest_channels(self):
        """Honest noisy links, 40 seeds: no abort, and no eavesdropping suspicion above the expected-noise baseline."""
        analyzer = SecurityAnalyzer(expected_noise_qber=0.03)
        alarms = suspicions = 0
        for seed in SEEDS:
            channel = QuantumChannel(noise=DepolarizingNoise.from_qber(0.03), rng=seed)
            analysis = analyzer.analyze(BB84Protocol(30_000, rng=1000 + seed, transmit=channel).run())
            alarms += analysis.should_abort
            suspicions += analysis.eavesdropping_suspected
        assert alarms == 0
        assert suspicions <= 2  # a 95%-ish interval can misfire occasionally, but rarely

    def test_full_attack_is_always_aborted(self):
        analyzer = SecurityAnalyzer()
        for seed in SEEDS:
            manager = AttackManager([InterceptResendAttack(1.0, rng=seed)])
            analysis = analyzer.analyze(BB84Protocol(30_000, rng=1000 + seed, transmit=manager).run())
            assert analysis.should_abort and analysis.eavesdropping_suspected

    def test_half_attack_is_never_trusted(self):
        """At p=0.5 the true QBER (12.5%) sits just above the 11% threshold, so a small sample may be
        INCONCLUSIVE rather than INSECURE -- but it must never be called SECURE, and Eve must be suspected."""
        analyzer = SecurityAnalyzer()
        statuses = set()
        for seed in SEEDS:
            manager = AttackManager([InterceptResendAttack(0.5, rng=seed)])
            analysis = analyzer.analyze(BB84Protocol(30_000, rng=1000 + seed, transmit=manager).run())
            assert not analysis.secure and analysis.eavesdropping_suspected
            statuses.add(analysis.status.value)
        assert statuses <= {"inconclusive", "insecure"}

    def test_upper_bound_covers_the_true_error_rate(self):
        """The one-sided Hoeffding bound is stated at confidence 1-eps; check the miss rate empirically."""
        analyzer = SecurityAnalyzer()
        misses = 0
        for seed in range(200):
            channel = QuantumChannel(noise=DepolarizingNoise(0.1), rng=seed)
            result = BB84Protocol(10_000, rng=5000 + seed, transmit=channel).run()
            analysis = analyzer.analyze(result)
            misses += ground_truth_qber(result) > analysis.estimate.upper_bound
        assert misses <= 1

    def test_interception_estimate_is_unbiased(self):
        analyzer = SecurityAnalyzer()
        for p in (0.2, 0.6, 1.0):
            estimates = []
            for seed in SEEDS:
                manager = AttackManager([InterceptResendAttack(p, rng=seed)])
                result = BB84Protocol(40_000, rng=1000 + seed, transmit=manager).run()
                estimates.append(analyzer.analyze(result).estimated_interception_fraction)
            assert abs(np.mean(estimates) - p) < 0.03


class TestKeyProcessing:
    @pytest.mark.parametrize("qber", [0.01, 0.03, 0.06, 0.09])
    def test_cascade_corrects_everything_with_reasonable_efficiency(self, qber):
        rng = np.random.default_rng(0)
        efficiencies = []
        for _ in range(20):
            alice = rng.integers(0, 2, 20_000, dtype=np.uint8)
            bob = alice ^ (rng.random(alice.size) < qber)
            outcome = CascadeErrorCorrector(rng=rng).correct(alice, bob.astype(np.uint8), qber)
            assert outcome.success and np.array_equal(outcome.corrected_key, alice)
            efficiencies.append(outcome.reconciliation_efficiency)
        assert 1.0 <= np.mean(efficiencies) < 1.45  # Shannon limit is 1.0; textbook Cascade sits near 1.1-1.3

    @pytest.mark.parametrize("qber", [0.0, 0.02, 0.05, 0.08])
    def test_secret_key_rate_stays_within_theory(self, qber):
        analyzer = SecurityAnalyzer(expected_noise_qber=qber)
        for seed in range(10):
            channel = QuantumChannel(noise=DepolarizingNoise.from_qber(qber), rng=seed)
            result = BB84Protocol(200_000, rng=3000 + seed, transmit=channel).run()
            key = KeyManager(analyzer=analyzer, rng=seed).process(result)
            assert key.success
            n, true_q = key.raw_key_length, ground_truth_qber(result)

            # never above the asymptotic limit with ideal error correction
            assert 0 < key.final_length < n * max(1e-9, 1 - 2 * binary_entropy(true_q)) + 1
            # reconciliation leaks at least the Shannon minimum and stays within a Cascade-like factor of it
            if qber > 0:
                assert 1.0 <= key.leaked_bits / (n * binary_entropy(true_q)) < 1.5
            # and the final length is exactly what the stated formula gives for that leakage
            bound = key.security.estimate.upper_bound
            assert key.final_length == final_key_length(n, bound, key.leaked_bits)

    def test_final_keys_are_balanced_and_pass_randomness_checks(self):
        ones = total = 0
        for seed in range(10):
            channel = QuantumChannel(noise=DepolarizingNoise.from_qber(0.03), rng=seed)
            result = BB84Protocol(200_000, rng=7000 + seed, transmit=channel).run()
            key = KeyManager(rng=seed).process(result)
            assert key.success and validate_keys(key.alice_key, key.bob_key).randomness_ok
            ones += int(key.alice_key.sum())
            total += key.final_length
        assert abs(ones / total - 0.5) < 5 * std_err(0.5, total)
