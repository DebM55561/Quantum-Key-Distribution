"""Integration and end-to-end tests: whole-stack scenarios, from qubits to encrypted messages."""

import base64
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.schemas.simulation import SimulationRequest
from app.config import Settings
from app.core.attacks import AttackManager, InterceptResendAttack
from app.core.bb84 import BB84Protocol
from app.core.encryption import AESEngine, DecryptionError, EncryptedMessage, generate_salt
from app.core.post_processing import KeyManager, KeyStatus, toeplitz_hash
from app.core.quantum_channel import DepolarizingNoise, LossModel, QuantumChannel
from app.core.security import SecurityAnalyzer, secret_key_fraction, validate_keys
from app.main import app as default_app
from app.main import create_app

EVE = {"name": "intercept_resend"}


def make_client(**settings):
    return TestClient(create_app(Settings(**settings)))


def simulate(client, **body):
    body.setdefault("num_qubits", 60000)
    body.setdefault("seed", 1)
    resp = client.post("/api/simulation/run", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


# ---------------------------------------------------------- engine, no HTTP
class TestEngineSessions:
    def test_honest_session_with_a_realistic_link(self):
        """25 km of fiber, 3% noise: distill a key, then talk both ways with it."""
        channel = QuantumChannel.from_fiber(
            25, detector_efficiency=0.8, noise=DepolarizingNoise.from_qber(0.03), rng=1
        )
        result = BB84Protocol(300_000, rng=2, transmit=channel).run()
        analyzer = SecurityAnalyzer(expected_noise_qber=0.03)
        assert analyzer.analyze(result).secure and not analyzer.analyze(result).eavesdropping_suspected

        key = KeyManager(analyzer=analyzer, rng=3).process(result)
        assert key.success and np.array_equal(key.alice_key, key.bob_key)
        assert validate_keys(key.alice_key, key.bob_key, min_length=128).valid
        assert result.detection_rate == pytest.approx(0.316 * 0.8, abs=0.01)

        salt = generate_salt()  # one public salt per session; a context per direction
        alice_to_bob_tx = AESEngine.from_key_bits(key.alice_key, salt=salt, context=b"a->b")
        alice_to_bob_rx = AESEngine.from_key_bits(key.bob_key, salt=salt, context=b"a->b")
        bob_to_alice_tx = AESEngine.from_key_bits(key.bob_key, salt=salt, context=b"b->a")
        bob_to_alice_rx = AESEngine.from_key_bits(key.alice_key, salt=salt, context=b"b->a")

        for i in range(20):
            msg = alice_to_bob_tx.encrypt(f"ping {i}", associated_data=str(i).encode())
            assert alice_to_bob_rx.decrypt_text(msg) == f"ping {i}"
            reply = bob_to_alice_tx.encrypt(f"pong {i}")
            assert bob_to_alice_rx.decrypt_text(reply) == f"pong {i}"
        with pytest.raises(DecryptionError):  # a message can't be replayed in the other direction
            bob_to_alice_rx.decrypt(alice_to_bob_tx.encrypt("x"))

    def test_final_key_never_beats_the_asymptotic_limit(self):
        channel = QuantumChannel(noise=DepolarizingNoise.from_qber(0.05), rng=1)
        result = BB84Protocol(200_000, rng=2, transmit=channel).run()
        key = KeyManager(rng=3).process(result)
        assert key.success
        limit = key.raw_key_length * secret_key_fraction(key.security.estimate.qber)
        assert 0 < key.final_length < limit  # leakage and finite-size margins only ever subtract

    def test_eve_session_yields_no_key(self):
        manager = AttackManager([InterceptResendAttack(1.0, rng=1)])
        result = BB84Protocol(60_000, rng=2, transmit=manager).run()
        key = KeyManager(rng=3).process(result)
        assert key.status is KeyStatus.INSECURE_CHANNEL and key.final_length == 0
        assert len(key.security.reasons) >= 2 and key.security.eavesdropping_suspected

    def test_total_loss_is_handled_gracefully(self):
        channel = QuantumChannel(loss=LossModel(transmittance=0.0), rng=1)
        result = BB84Protocol(5000, rng=2, transmit=channel).run()
        key = KeyManager(rng=3).process(result)
        assert result.sift.num_detected == 0 and key.status is KeyStatus.INSUFFICIENT_SAMPLE

    def test_privacy_amplification_leaves_a_partial_eavesdropper_guessing(self):
        """Eve attacks 20% of the qubits and keeps her measurements; the final key still looks random to her."""
        attack = InterceptResendAttack(0.2, rng=11)
        result = BB84Protocol(120_000, rng=12, transmit=AttackManager([attack])).run()
        key = KeyManager(rng=13).process(result)
        assert key.success and key.security.eavesdropping_suspected

        report = attack.last_report
        raw_positions = result.sift.indices[result.key_indices]  # which transmitted qubits the key came from
        coin_flips = np.random.default_rng(99).integers(0, 2, raw_positions.size)
        guess = np.where(report.intercepted[raw_positions], report.eve_bits[raw_positions], coin_flips).astype(np.uint8)

        # before privacy amplification Eve has a real edge: 0.5 + p/4 = 55% of the raw key bits right
        assert 0.52 < np.mean(guess == result.alice_key) < 0.58
        # after it, her best reconstruction of the final key is no better than chance
        eve_final = toeplitz_hash(guess, key.seed, key.final_length)
        assert abs(np.mean(eve_final == key.alice_key) - 0.5) < 0.03

    def test_one_seed_reproduces_the_entire_pipeline(self):
        def session():
            channel = QuantumChannel.from_fiber(10, noise=DepolarizingNoise(0.06), rng=5)
            manager = AttackManager([InterceptResendAttack(0.1, rng=6)], channel=channel)
            result = BB84Protocol(80_000, rng=7, transmit=manager).run()
            return KeyManager(rng=8).process(result)

        a, b = session(), session()
        assert a.success and np.array_equal(a.alice_key, b.alice_key) and np.array_equal(a.seed, b.seed)
        assert a.leaked_bits == b.leaked_bits


# ------------------------------------------------------------ HTTP scenarios
class TestHttpScenarios:
    def test_honest_walkthrough(self):
        c = make_client()
        sim = simulate(c, channel={"fiber_length_km": 5, "noise": [{"type": "depolarizing", "qber": 0.02}]})
        assert sim["security"]["status"] == "secure" and not sim["security"]["eavesdropping_suspected"]
        key_id = sim["key"]["key_id"]

        # the stored simulation can be re-analyzed on demand, with the same verdict
        again = c.post("/api/security/analyze", json={"simulation_id": sim["simulation_id"]}).json()
        assert again == sim["security"]
        assert c.get(f"/api/security/keys/{key_id}/validation").json()["valid"]

        sealed = c.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": "launch codes", "context": "s1"}).json()
        opened = c.post(
            "/api/encryption/decrypt",
            json={"key_id": key_id, "message": sealed["message"], "salt": sealed["salt"], "context": "s1"},
        )
        assert opened.json()["plaintext"] == "launch codes"

        # once the key is deleted, the ciphertext is unreadable through the service
        assert c.delete(f"/api/encryption/keys/{key_id}").status_code == 204
        gone = c.post(
            "/api/encryption/decrypt",
            json={"key_id": key_id, "message": sealed["message"], "salt": sealed["salt"], "context": "s1"},
        )
        assert gone.status_code == 404

    def test_full_attack_walkthrough(self):
        c = make_client()
        sim = simulate(c, attacks=[EVE])
        assert sim["security"]["should_abort"] and sim["key"]["status"] == "insecure_channel"
        assert c.get("/api/encryption/keys").json()["keys"] == []
        verdict = c.post("/api/security/analyze", json={"simulation_id": sim["simulation_id"]}).json()
        assert verdict["status"] == "insecure" and verdict["estimated_interception_fraction"] > 0.9
        # the analyst can ask what-if questions about the same disclosed sample
        lenient = c.post(
            "/api/security/analyze", json={"simulation_id": sim["simulation_id"], "settings": {"abort_threshold": 0.3}}
        ).json()
        assert lenient["status"] == "secure" and lenient["eavesdropping_suspected"]

    def test_partial_attack_walkthrough_keeps_message_integrity(self):
        c = make_client()
        sim = simulate(c, num_qubits=100_000, attacks=[{**EVE, "parameters": {"interception_probability": 0.2}}])
        assert sim["key"]["success"] and sim["security"]["eavesdropping_suspected"]
        key_id = sim["key"]["key_id"]
        sealed = c.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": "payload"}).json()
        forged = dict(sealed["message"])
        raw = bytearray(base64.b64decode(forged["ciphertext"]))
        raw[3] ^= 0x40
        forged["ciphertext"] = base64.b64encode(bytes(raw)).decode()
        bad = c.post("/api/encryption/decrypt", json={"key_id": key_id, "message": forged, "salt": sealed["salt"]})
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "decryption_failed"

    def test_eve_sweep_matches_theory(self):
        """Sweep Eve's interception probability and watch QBER, suspicion and the verdict respond."""
        c = make_client()
        rows = []
        for p in np.linspace(0, 1, 11):
            attacks = [{**EVE, "parameters": {"interception_probability": float(p)}}] if p > 0 else []
            sim = simulate(c, num_qubits=100_000, seed=100, attacks=attacks)
            rows.append((p, sim))
        for p, sim in rows:
            assert sim["ground_truth_qber"] == pytest.approx(p / 4, abs=0.012)
            assert sim["security"]["eavesdropping_suspected"] == (p >= 0.1)
            if p <= 0.3:
                assert sim["security"]["status"] == "secure" and sim["key"]["success"]
            if p >= 0.5:
                assert sim["security"]["status"] == "insecure" and not sim["key"]["success"]
        qbers = [sim["qber"]["qber"] for _, sim in rows]
        assert all(b > a for a, b in zip(qbers, qbers[1:], strict=False))  # more Eve, more errors

    def test_responses_are_self_consistent_across_a_grid_of_configurations(self):
        c = make_client()
        rng = np.random.default_rng(2024)
        for i in range(24):
            body = {
                "num_qubits": int(rng.integers(5_000, 60_000)),
                "seed": i,
                "sample_fraction": float(rng.uniform(0.05, 0.3)),
                "channel": {
                    "fiber_length_km": float(rng.uniform(0, 30)),
                    "detector_efficiency": float(rng.uniform(0.5, 1)),
                    "noise": [{"type": "depolarizing", "qber": float(rng.uniform(0, 0.08))}],
                },
                "attacks": [{**EVE, "parameters": {"interception_probability": float(rng.uniform(0, 0.4))}}]
                if rng.random() < 0.5
                else [],
            }
            sim = simulate(c, **body)
            n = sim["counts"]
            assert n["sifted"] <= n["detected"] <= n["num_qubits"] == body["num_qubits"]
            assert n["sample"] + n["key"] == n["sifted"]
            if sim["qber"] is not None:
                q = sim["qber"]
                assert q["sample_size"] == n["sample"]
                assert q["ci_low"] <= q["qber"] <= q["ci_high"] <= 1 and q["qber"] <= q["upper_bound"]
                assert sim["ground_truth_qber"] <= q["upper_bound"]  # the one-sided bound holds
                assert sim["security"]["qber"] == q["qber"]
            key = sim["key"]
            if key["success"]:
                assert key["final_key_length"] <= key["raw_key_length"] == n["key"]
                assert c.get(f"/api/encryption/keys/{key['key_id']}").status_code == 200
                assert c.get(f"/api/security/keys/{key['key_id']}/validation").json()["keys_match"]
            else:
                assert key["key_id"] is None and key["final_key_length"] == 0

    def test_same_seed_gives_the_same_keys_in_two_independent_apps(self):
        a, b = make_client(), make_client()
        body = {
            "num_qubits": 50_000,
            "seed": 77,
            "channel": {"fiber_length_km": 10, "noise": [{"type": "misalignment", "error_rate": 0.03}]},
            "attacks": [{**EVE, "parameters": {"interception_probability": 0.1}}],
        }
        sim_a, sim_b = simulate(a, **body), simulate(b, **body)
        for field in ("counts", "qber", "ground_truth_qber", "security"):
            assert sim_a[field] == sim_b[field]
        key_a = a.app.state.container.key_store.get(sim_a["key"]["key_id"])
        key_b = b.app.state.container.key_store.get(sim_b["key"]["key_id"])
        assert np.array_equal(key_a.alice_key, key_b.alice_key)

    def test_module_level_app_is_servable(self):
        c = TestClient(default_app)
        assert c.get("/health").json()["status"] == "ok"
        assert c.get("/api/attacks").status_code == 200

    @pytest.mark.parametrize(
        "method, path, status",
        # GET /api/simulation/run is parsed as GET /api/simulation/{id} with id="run": an unknown id, so 404
        [("get", "/api/nope", 404), ("put", "/api/simulation/run", 405), ("get", "/api/simulation/run", 404)],
    )
    def test_unknown_routes_and_methods(self, method, path, status):
        assert getattr(make_client(), method)(path).status_code == status

    def test_malformed_bodies(self):
        c = make_client()
        assert c.post("/api/simulation/run", content=b"{not json", headers={"content-type": "application/json"}).status_code == 422
        assert c.post("/api/simulation/run", content=b"num_qubits=5", headers={"content-type": "text/plain"}).status_code == 422
        assert c.post("/api/simulation/run", json=[1, 2, 3]).status_code == 422


# -------------------------------------------------------------- concurrency
class TestConcurrency:
    def test_parallel_http_requests_are_independent_and_deterministic(self):
        c = make_client()

        def work(seed):
            return seed, simulate(c, num_qubits=20_000, seed=seed)

        seeds = [1, 2, 3, 4] * 4  # every seed appears four times, in parallel
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(work, seeds))
        by_seed = {}
        for seed, sim in results:
            by_seed.setdefault(seed, []).append(sim)
        for sims in by_seed.values():
            assert len(sims) == 4
            assert all(s["counts"] == sims[0]["counts"] and s["qber"] == sims[0]["qber"] for s in sims)
        assert len({s["simulation_id"] for _, s in results}) == 16
        assert len(c.get("/api/simulation?limit=500").json()["simulations"]) == 16
        assert len(c.get("/api/encryption/keys").json()["keys"]) == 16

    def test_stores_respect_their_capacity_under_load(self):
        c = make_client(max_stored_simulations=5, max_stored_keys=3)
        service = c.app.state.container.simulation
        req = SimulationRequest(num_qubits=20_000)

        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(lambda _: service.run(req), range(24)))
        assert len({r.simulation_id for r in responses}) == 24
        assert len(c.app.state.container.simulation_store) == 5
        assert len(c.app.state.container.key_store) <= 3

    def test_parallel_encrypt_and_decrypt_with_one_key(self):
        c = make_client()
        key_id = simulate(c)["key"]["key_id"]

        def roundtrip(i):
            sealed = c.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": f"msg-{i}"}).json()
            opened = c.post(
                "/api/encryption/decrypt", json={"key_id": key_id, "message": sealed["message"], "salt": sealed["salt"]}
            ).json()
            return opened["plaintext"], sealed["message"]["nonce"]

        with ThreadPoolExecutor(max_workers=8) as pool:
            out = list(pool.map(roundtrip, range(40)))
        assert [text for text, _ in out] == [f"msg-{i}" for i in range(40)]
        assert len({nonce for _, nonce in out}) == 40

    def test_engine_nonce_guard_is_thread_safe(self):
        engine = AESEngine(bytes(32))
        with ThreadPoolExecutor(max_workers=8) as pool:
            msgs = list(pool.map(lambda i: engine.encrypt(b"m"), range(400)))
        assert len({m.nonce for m in msgs}) == 400
        assert all(isinstance(m, EncryptedMessage) for m in msgs)
