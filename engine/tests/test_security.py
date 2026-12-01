"""Phase 4 tests: core/security."""

import json
import math

import numpy as np
import pytest

from app.core.attacks import AttackManager, InterceptResendAttack
from app.core.bb84 import BB84Protocol
from app.core.quantum_channel import DepolarizingNoise, QuantumChannel
from app.core.security import (
    QBER_ABORT_THRESHOLD,
    QberEstimate,
    SecurityAnalyzer,
    SecurityStatus,
    binary_entropy,
    compute_qber,
    confirm_keys,
    count_errors,
    estimate_from_result,
    estimate_qber,
    hoeffding_margin,
    key_hash,
    keys_match,
    monobit_p_value,
    runs_p_value,
    secret_key_fraction,
    validate_keys,
    wilson_interval,
)


def run(n=40000, seed=1, eve=None, noise=None, sample_fraction=0.1):
    channel = QuantumChannel(noise=noise, rng=seed + 500) if noise is not None else None
    attacks = [eve] if eve is not None else []
    transmit = AttackManager(attacks, channel=channel)
    return BB84Protocol(n, sample_fraction=sample_fraction, rng=seed, transmit=transmit).run()


# ---------------------------------------------------------------------- qber
class TestQber:
    def test_binary_entropy_values(self):
        assert binary_entropy(0.0) == 0.0 and binary_entropy(1.0) == 0.0
        assert binary_entropy(0.5) == pytest.approx(1.0)
        assert binary_entropy(0.11) == pytest.approx(0.4999, abs=1e-3)
        assert binary_entropy(0.2) == pytest.approx(binary_entropy(0.8))
        assert np.allclose(binary_entropy([0.0, 0.5, 1.0]), [0.0, 1.0, 0.0])
        with pytest.raises(ValueError):
            binary_entropy(1.1)

    def test_count_and_compute(self):
        assert count_errors([0, 1, 1, 0], [0, 0, 1, 1]) == 2
        assert compute_qber([0, 1, 1, 0], [0, 0, 1, 1]) == 0.5
        with pytest.raises(ValueError):
            count_errors([0, 1], [0])
        with pytest.raises(ValueError):
            compute_qber([], [])

    def test_hoeffding_margin(self):
        assert hoeffding_margin(1000, 0.99) == pytest.approx(math.sqrt(math.log(100) / 2000))
        assert hoeffding_margin(4000, 0.99) == pytest.approx(hoeffding_margin(1000, 0.99) / 2)
        with pytest.raises(ValueError):
            hoeffding_margin(0)
        with pytest.raises(ValueError):
            hoeffding_margin(10, 1.0)

    def test_wilson_interval(self):
        low, high = wilson_interval(50, 1000, 0.95)
        assert low == pytest.approx(0.0381, abs=5e-4) and high == pytest.approx(0.0653, abs=5e-4)
        low0, high0 = wilson_interval(0, 100, 0.99)
        assert low0 == 0.0 and 0.0 < high0 < 0.1
        low1, high1 = wilson_interval(100, 100, 0.99)
        assert high1 == 1.0 and low1 > 0.9
        # no errors can never put the lower bound above zero
        assert all(wilson_interval(0, n, c)[0] == 0.0 for n in (1, 7, 1000, 10**6) for c in (0.5, 0.99, 0.999999))
        with pytest.raises(ValueError):
            wilson_interval(11, 10)

    def test_wilson_coverage(self):
        rng = np.random.default_rng(0)
        true_p, n, trials = 0.07, 500, 2000
        errs = rng.binomial(n, true_p, size=trials)
        covered = [wilson_interval(int(e), n, 0.95)[0] <= true_p <= wilson_interval(int(e), n, 0.95)[1] for e in errs]
        assert np.mean(covered) == pytest.approx(0.95, abs=0.02)

    def test_hoeffding_bound_holds(self):
        rng = np.random.default_rng(1)
        true_p, n, trials = 0.07, 300, 5000
        errs = rng.binomial(n, true_p, size=trials) / n
        upper = errs + hoeffding_margin(n, 0.99)
        assert np.mean(upper >= true_p) >= 0.99

    def test_estimate_fields(self):
        est = estimate_qber([0] * 90 + [1] * 10, [0] * 80 + [1] * 20, confidence=0.95)
        assert isinstance(est, QberEstimate)
        assert (est.sample_size, est.num_errors, est.qber) == (100, 10, 0.1)
        assert est.ci_low < est.qber < est.ci_high
        assert est.upper_bound == pytest.approx(0.1 + est.margin)
        with pytest.raises(ValueError):
            estimate_qber([], [])

    def test_estimate_from_ideal_result(self):
        est = estimate_from_result(run(n=5000))
        assert est.qber == 0.0 and est.num_errors == 0 and est.sample_size > 0


# ------------------------------------------------------------ secret fraction
class TestSecretFraction:
    def test_threshold_is_where_fraction_vanishes(self):
        assert secret_key_fraction(0.0) == 1.0
        assert secret_key_fraction(QBER_ABORT_THRESHOLD) == pytest.approx(0.0, abs=2e-3)
        assert secret_key_fraction(0.10) > 0.0
        assert secret_key_fraction(0.12) == 0.0

    def test_monotone_decreasing(self):
        vals = [secret_key_fraction(e) for e in np.linspace(0, 0.11, 12)]
        assert all(a > b for a, b in zip(vals, vals[1:], strict=False))  # consecutive pairs

    def test_no_comeback_above_half(self):
        assert secret_key_fraction(0.5) == 0.0 and secret_key_fraction(0.9) == 0.0
        with pytest.raises(ValueError):
            secret_key_fraction(1.5)


# ------------------------------------------------------------------ analyzer
class TestAnalyzer:
    def test_parameter_validation(self):
        with pytest.raises(ValueError):
            SecurityAnalyzer(abort_threshold=0.6)
        with pytest.raises(ValueError):
            SecurityAnalyzer(confidence=1.0)
        with pytest.raises(ValueError):
            SecurityAnalyzer(expected_noise_qber=0.5)

    def test_clean_channel_is_secure(self):
        rep = SecurityAnalyzer().analyze(run())
        assert rep.status is SecurityStatus.SECURE and rep.secure and not rep.should_abort
        assert not rep.eavesdropping_suspected
        assert rep.estimated_interception_fraction == 0.0
        assert rep.secret_key_fraction == 1.0

    def test_full_intercept_resend_is_insecure(self):
        rep = SecurityAnalyzer().analyze(run(eve=InterceptResendAttack(1.0, rng=2)))
        assert rep.status is SecurityStatus.INSECURE and rep.should_abort
        assert rep.estimate.qber == pytest.approx(0.25, abs=0.03)
        assert rep.eavesdropping_suspected
        assert rep.estimated_interception_fraction == pytest.approx(1.0, abs=0.12)
        assert rep.secret_key_fraction == 0.0

    def test_partial_attack_is_flagged_below_abort_threshold(self):
        rep = SecurityAnalyzer().analyze(run(eve=InterceptResendAttack(0.2, rng=3)))
        assert rep.status is SecurityStatus.SECURE  # QBER ~5% < 11%, key usable...
        assert rep.eavesdropping_suspected  # ...but Eve is detected anyway
        assert rep.estimated_interception_fraction == pytest.approx(0.2, abs=0.08)

    def test_small_sample_is_inconclusive(self):
        rep = SecurityAnalyzer().analyze(run(n=300, sample_fraction=0.1))
        assert rep.estimate.num_errors == 0
        assert rep.status is SecurityStatus.INCONCLUSIVE
        assert not rep.secure and not rep.should_abort

    def test_expected_noise_suppresses_false_alarm(self):
        noise = DepolarizingNoise.from_qber(0.04)
        res = run(n=100000, noise=noise)
        assert SecurityAnalyzer().analyze(res).eavesdropping_suspected  # naive: looks like Eve
        rep = SecurityAnalyzer(expected_noise_qber=noise.expected_qber).analyze(res)
        assert not rep.eavesdropping_suspected  # accounting for the channel: no Eve

    def test_eve_hiding_behind_noise_is_still_found(self):
        noise = DepolarizingNoise.from_qber(0.04)
        res = run(n=200000, noise=noise, eve=InterceptResendAttack(0.2, rng=4))
        rep = SecurityAnalyzer(expected_noise_qber=0.04, confidence=0.99).analyze(res)
        assert rep.eavesdropping_suspected
        assert rep.estimated_interception_fraction == pytest.approx(0.2, abs=0.06)

    def test_custom_threshold(self):
        res = run(eve=InterceptResendAttack(0.2, rng=5))  # QBER ~5%
        assert SecurityAnalyzer(abort_threshold=0.03).analyze(res).should_abort

    def test_analyze_sample_matches_analyze(self):
        res = run(n=5000)
        a = SecurityAnalyzer()
        assert a.analyze(res).to_dict() == a.analyze_sample(res.alice_sample_bits, res.bob_sample_bits).to_dict()

    def test_empty_sample_raises(self):
        with pytest.raises(ValueError):
            SecurityAnalyzer().analyze_sample([], [])

    def test_to_dict_is_json_serializable(self):
        d = SecurityAnalyzer().analyze(run(n=5000, eve=InterceptResendAttack(1.0, rng=6))).to_dict()
        parsed = json.loads(json.dumps(d))
        assert parsed["status"] == "insecure" and parsed["should_abort"] is True
        assert isinstance(parsed["reasons"], list) and parsed["reasons"]


# ------------------------------------------------------------ key validation
class TestKeyValidation:
    def test_keys_match_and_hash(self):
        assert keys_match([0, 1, 1], [0, 1, 1])
        assert not keys_match([0, 1, 1], [0, 1, 0])
        assert not keys_match([0, 1], [0, 1, 0])
        assert confirm_keys([0, 1, 1], [0, 1, 1]) and not confirm_keys([0, 1, 1], [0, 1, 0])

    def test_hash_is_length_prefixed(self):
        assert key_hash([0]) != key_hash([0, 0])
        assert len(key_hash([1, 0, 1])) == 64

    def test_nist_example_vectors(self):
        # NIST SP 800-22 worked examples
        assert monobit_p_value([int(c) for c in "1011010101"]) == pytest.approx(0.527089, abs=1e-5)
        assert runs_p_value([int(c) for c in "1001101011"]) == pytest.approx(0.147232, abs=1e-5)

    def test_runs_pretest_fails_on_biased_key(self):
        assert runs_p_value([1] * 95 + [0] * 5) == 0.0

    def test_random_keys_pass(self):
        res = run(n=20000, seed=7)
        rep = validate_keys(res.alice_key, res.bob_key, min_length=100)
        assert rep.valid and rep.keys_match and rep.hash_match
        assert rep.num_mismatches == 0 and rep.randomness_ok is True
        assert rep.alice_length == rep.bob_length == res.key_length

    def test_mismatched_keys_invalid(self):
        res = run(n=20000, seed=8, eve=InterceptResendAttack(1.0, rng=9))
        rep = validate_keys(res.alice_key, res.bob_key)
        assert not rep.valid and not rep.keys_match and not rep.hash_match
        assert rep.num_mismatches > 0

    def test_length_mismatch(self):
        rep = validate_keys([0, 1, 1], [0, 1])
        assert not rep.keys_match and rep.num_mismatches is None and not rep.valid

    def test_empty_key_is_never_valid(self):
        assert not validate_keys([], []).valid

    def test_min_length(self):
        key = [0, 1] * 3
        assert validate_keys(key, key, min_length=6).length_ok
        assert not validate_keys(key, key, min_length=7).valid

    def test_short_keys_skip_randomness(self):
        rep = validate_keys([0, 1, 1, 0], [0, 1, 1, 0])
        assert rep.monobit_p_value is None and rep.randomness_ok is None and rep.valid

    def test_all_zero_key_fails_randomness(self):
        key = np.zeros(500, dtype=int)
        rep = validate_keys(key, key)
        assert rep.keys_match and rep.randomness_ok is False and not rep.valid

    def test_alternating_key_fails_runs_test(self):
        key = np.tile([0, 1], 250)
        rep = validate_keys(key, key)
        assert rep.monobit_p_value == pytest.approx(1.0)  # perfectly balanced...
        assert rep.runs_p_value < 0.01  # ...but far too regular
        assert rep.randomness_ok is False

    def test_argument_validation(self):
        with pytest.raises(ValueError):
            validate_keys([0], [0], min_length=0)
        with pytest.raises(ValueError):
            validate_keys([0], [0], randomness_alpha=1.5)

    def test_report_to_dict(self):
        d = validate_keys([0, 1] * 60, [0, 1] * 60).to_dict()
        assert d["valid"] is False and json.loads(json.dumps(d))["alice_length"] == 120
