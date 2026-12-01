"""Phase 7 tests: config, helpers, services and the HTTP API."""

import base64

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.schemas.simulation import ChannelConfig
from app.config import Settings
from app.core.post_processing import KeyResult, KeyStatus
from app.main import create_app
from app.services.simulation_service import SimulationStore, expected_baseline_qber
from app.utils.helpers import array_to_bitstring, bitstring_to_array, combine_independent_errors


def make_client(**settings):
    return TestClient(create_app(Settings(**settings)))


@pytest.fixture
def client():
    return make_client()


def run(client, **body):
    body.setdefault("num_qubits", 40000)
    body.setdefault("seed", 1)
    resp = client.post("/api/simulation/run", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


EVE = {"name": "intercept_resend"}


# -------------------------------------------------------------------- config
class TestSettings:
    def test_defaults(self):
        s = Settings.from_env({})
        assert s.max_qubits == 1_000_000 and s.docs_enabled and s.cors_origins == ()

    def test_reads_environment(self):
        s = Settings.from_env(
            {
                "BB84_MAX_QUBITS": "5000",
                "BB84_LOG_LEVEL": "debug",
                "BB84_DOCS_ENABLED": "no",
                "BB84_CORS_ORIGINS": "http://a.test, http://b.test",
                "BB84_ENVIRONMENT": "production",
            }
        )
        assert (s.max_qubits, s.log_level, s.docs_enabled) == (5000, "DEBUG", False)
        assert s.cors_origins == ("http://a.test", "http://b.test") and s.environment == "production"

    def test_blank_values_use_defaults(self):
        assert Settings.from_env({"BB84_MAX_QUBITS": "  "}).max_qubits == 1_000_000

    @pytest.mark.parametrize(
        "env", [{"BB84_MAX_QUBITS": "lots"}, {"BB84_MAX_QUBITS": "0"}, {"BB84_LOG_LEVEL": "loud"}, {"BB84_DOCS_ENABLED": "maybe"}]
    )
    def test_invalid_values_rejected(self, env):
        with pytest.raises(ValueError):
            Settings.from_env(env)


class TestHelpers:
    def test_bitstring_roundtrip(self):
        bits = np.array([1, 0, 1, 1, 0], dtype=np.uint8)
        assert array_to_bitstring(bits) == "10110"
        assert np.array_equal(bitstring_to_array("10110"), bits)
        assert bitstring_to_array("").size == 0

    @pytest.mark.parametrize("bad", ["012", "abc", "1 0"])
    def test_bitstring_rejects_other_characters(self, bad):
        with pytest.raises(ValueError):
            bitstring_to_array(bad)

    def test_combine_errors(self):
        assert combine_independent_errors(0.25, 0.05) == pytest.approx(0.25 + 0.05 - 2 * 0.25 * 0.05)
        assert combine_independent_errors(0.0, 0.3) == 0.3

    def test_simulation_store_capacity(self):
        with pytest.raises(ValueError):
            SimulationStore(0)


class TestExpectedBaseline:
    def test_clean_channel(self):
        assert expected_baseline_qber(ChannelConfig()) == 0.0

    def test_single_noise_is_exact(self):
        cfg = ChannelConfig(noise=[{"type": "depolarizing", "qber": 0.04}])
        assert expected_baseline_qber(cfg) == pytest.approx(0.04)

    def test_two_noises_combine(self):
        cfg = ChannelConfig(noise=[{"type": "depolarizing", "qber": 0.04}] * 2)
        assert expected_baseline_qber(cfg) == pytest.approx(combine_independent_errors(0.04, 0.04))

    def test_loss_alone_adds_nothing(self):
        assert expected_baseline_qber(ChannelConfig(fiber_length_km=50)) == 0.0

    def test_dark_counts_raise_baseline(self):
        base = expected_baseline_qber(ChannelConfig(fiber_length_km=100, dark_count_prob=0.001))
        assert 0.0 < base < 0.5
        assert expected_baseline_qber(ChannelConfig(fiber_length_km=1000, dark_count_prob=0.1)) == pytest.approx(0.499)


# ---------------------------------------------------------------------- meta
class TestMeta:
    def test_health_and_root(self, client):
        assert client.get("/health").json()["status"] == "ok"
        root = client.get("/").json()
        assert root["docs"] == "/docs" and root["api"] == "/api"

    def test_openapi_and_docs(self, client):
        paths = client.get("/openapi.json").json()["paths"]
        for p in ("/api/simulation/run", "/api/attacks", "/api/security/analyze", "/api/encryption/encrypt"):
            assert p in paths
        assert client.get("/docs").status_code == 200

    def test_docs_can_be_disabled(self):
        c = make_client(docs_enabled=False)
        assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404
        assert c.get("/health").status_code == 200

    def test_cors(self):
        c = make_client(cors_origins=("http://ui.test",))
        resp = c.get("/health", headers={"Origin": "http://ui.test"})
        assert resp.headers["access-control-allow-origin"] == "http://ui.test"
        resp = c.get("/health", headers={"Origin": "http://evil.test"})
        assert "access-control-allow-origin" not in resp.headers

    def test_apps_have_independent_state(self):
        a, b = make_client(), make_client()
        sim = run(a)
        assert b.get(f"/api/simulation/{sim['simulation_id']}").status_code == 404


# ---------------------------------------------------------------- simulation
class TestSimulation:
    def test_clean_run(self, client):
        sim = run(client)
        c = sim["counts"]
        assert c["num_qubits"] == c["detected"] == 40000
        assert abs(c["sifted"] - 20000) < 600 and c["sample"] + c["key"] == c["sifted"]
        assert sim["security"]["status"] == "secure" and sim["security"]["secure"]
        assert sim["qber"]["qber"] == 0.0 and sim["ground_truth_qber"] == 0.0
        assert sim["key"]["success"] and sim["key"]["key_id"] and sim["key"]["final_key_length"] > 0
        assert sim["key"]["verification_passed"] is True and sim["key"]["reconciliation"]["passes"] == 4
        assert sim["attacks"] == [] and sim["expected"]["noise_qber"] == 0.0
        assert sim["config"]["seed"] == 1 and sim["detection_rate"] == 1.0

    def test_key_bits_never_appear(self, client):
        text = client.post("/api/simulation/run", json={"num_qubits": 20000, "seed": 3}).text
        assert '"key":' in text  # the summary object...
        assert '"seed":' not in text.split('"key":')[1].split('"attacks"')[0]  # ...with no bits or seed

    def test_seed_makes_runs_reproducible(self, client):
        a, b = run(client, seed=7), run(client, seed=7)
        assert a["simulation_id"] != b["simulation_id"]
        for k in ("counts", "qber", "ground_truth_qber"):
            assert a[k] == b[k]
        assert a["key"]["final_key_length"] == b["key"]["final_key_length"]
        assert a["key"]["key_id"] != b["key"]["key_id"]
        assert run(client, seed=8)["counts"]["sifted"] != a["counts"]["sifted"]

    def test_full_intercept_resend_is_detected(self, client):
        sim = run(client, attacks=[EVE])
        assert sim["security"]["status"] == "insecure" and sim["security"]["should_abort"]
        assert sim["ground_truth_qber"] == pytest.approx(0.25, abs=0.02)
        assert sim["key"]["status"] == "insecure_channel" and sim["key"]["key_id"] is None
        assert sim["expected"]["attack_qber"] == 0.25
        eve = sim["attacks"][0]
        assert eve["num_intercepted"] == 40000 and eve["interception_rate"] == 1.0
        assert eve["eve_reliable_knowledge_fraction"] == pytest.approx(0.5, abs=0.03)

    def test_partial_attack_is_flagged_but_key_survives(self, client):
        sim = run(client, num_qubits=100000, attacks=[{**EVE, "parameters": {"interception_probability": 0.2}}])
        sec = sim["security"]
        assert sec["status"] == "secure" and sec["eavesdropping_suspected"]
        assert sec["estimated_interception_fraction"] == pytest.approx(0.2, abs=0.06)
        assert sim["key"]["success"]

    def test_disabled_attack_does_nothing(self, client):
        sim = run(client, attacks=[{**EVE, "enabled": False}])
        assert sim["qber"]["qber"] == 0.0 and sim["attacks"][0]["enabled"] is False
        assert sim["attacks"][0]["num_intercepted"] == 0

    def test_channel_noise_with_automatic_baseline(self, client):
        noise = [{"type": "depolarizing", "qber": 0.04}]
        sim = run(client, num_qubits=100000, channel={"noise": noise})
        assert sim["expected"]["noise_qber"] == pytest.approx(0.04)
        assert sim["ground_truth_qber"] == pytest.approx(0.04, abs=0.01)
        assert sim["security"]["eavesdropping_suspected"] is False  # the baseline explains the errors
        naive = run(client, num_qubits=100000, channel={"noise": noise}, analyzer={"expected_noise_qber": 0.0})
        assert naive["security"]["eavesdropping_suspected"] is True  # without it, noise looks like Eve

    @pytest.mark.parametrize(
        "noise",
        [
            {"type": "none"},
            {"type": "bit_flip", "p": 0.1},
            {"type": "phase_flip", "p": 0.1},
            {"type": "depolarizing", "p": 0.1},
            {"type": "pauli", "px": 0.02, "py": 0.01, "pz": 0.02},
            {"type": "misalignment", "angle_degrees": 5},
            {"type": "misalignment", "error_rate": 0.03},
        ],
    )
    def test_every_noise_type_runs(self, client, noise):
        sim = run(client, num_qubits=20000, channel={"noise": [noise]})
        assert sim["counts"]["sifted"] > 0

    def test_fiber_loss(self, client):
        sim = run(client, num_qubits=100000, channel={"fiber_length_km": 50})
        assert sim["detection_rate"] == pytest.approx(0.1, abs=0.01)
        assert sim["expected"]["detection_rate"] == pytest.approx(0.1)
        assert sim["counts"]["detected"] < 12000 and sim["ground_truth_qber"] == 0.0

    def test_total_loss_gives_no_estimate(self, client):
        sim = run(client, num_qubits=100, channel={"fiber_length_km": 1000})
        assert sim["qber"] is None and sim["security"] is None
        assert sim["key"]["status"] == "insufficient_sample"

    def test_generate_key_false(self, client):
        sim = run(client, generate_key=False)
        assert sim["key"] is None and sim["security"]["status"] == "secure"
        assert client.get("/api/encryption/keys").json()["keys"] == []

    def test_sample_fraction_zero_is_inconclusive_not_a_crash(self, client):
        sim = run(client, num_qubits=2000, sample_fraction=0.0)
        assert sim["qber"] is None and sim["key"]["status"] == "insufficient_sample"

    def test_multiple_attackers(self, client):
        sim = run(client, attacks=[EVE, EVE])
        assert len(sim["attacks"]) == 2 and sim["ground_truth_qber"] == pytest.approx(0.375, abs=0.02)
        assert sim["expected"]["attack_qber"] is None

    @pytest.mark.parametrize(
        "body",
        [
            {"num_qubits": 0},
            {"num_qubits": 10**8},
            {"sample_fraction": 1.5},
            {"seed": -1},
            {"surprise": True},
            {"channel": {"detector_efficiency": 2}},
            {"channel": {"noise": [{"type": "depolarizing"}]}},
            {"channel": {"noise": [{"type": "depolarizing", "p": 0.1, "qber": 0.05}]}},
            {"channel": {"noise": [{"type": "sparkles"}]}},
            {"channel": {"noise": [{"type": "bit_flip", "p": 2}]}},
            {"channel": {"noise": [{"type": "pauli", "px": 0.6, "py": 0.6}]}},
            {"channel": {"noise": [{"type": "misalignment"}]}},
            {"analyzer": {"abort_threshold": 0.7}},
        ],
    )
    def test_invalid_requests_are_422(self, client, body):
        assert client.post("/api/simulation/run", json=body).status_code == 422

    def test_server_qubit_limit(self):
        c = make_client(max_qubits=1000)
        resp = c.post("/api/simulation/run", json={"num_qubits": 5000})
        assert resp.status_code == 422 and resp.json()["error"]["code"] == "invalid_request"
        assert "limit of 1000" in resp.json()["error"]["message"]

    @pytest.mark.parametrize(
        "attack",
        [{"name": "teleport"}, {**EVE, "parameters": {"bogus": 1}}, {**EVE, "parameters": {"interception_probability": 2}},
         {**EVE, "parameters": {"rng": 5}}, {**EVE, "parameters": {"eve_basis": 7}}],
    )
    def test_invalid_attacks_are_422(self, client, attack):
        resp = client.post("/api/simulation/run", json={"num_qubits": 1000, "attacks": [attack]})
        assert resp.status_code == 422 and resp.json()["error"]["code"] == "invalid_request"

    def test_get_list_delete(self, client):
        first, second = run(client, seed=1), run(client, seed=2, attacks=[EVE])
        got = client.get(f"/api/simulation/{first['simulation_id']}")
        assert got.status_code == 200 and got.json() == first
        listing = client.get("/api/simulation").json()["simulations"]
        assert [s["simulation_id"] for s in listing] == [second["simulation_id"], first["simulation_id"]]  # newest first
        assert listing[0]["attacked"] and listing[0]["security_status"] == "insecure" and not listing[1]["attacked"]
        assert client.get("/api/simulation?limit=1").json()["simulations"][0]["simulation_id"] == second["simulation_id"]
        assert client.delete(f"/api/simulation/{first['simulation_id']}").status_code == 204
        missing = client.get(f"/api/simulation/{first['simulation_id']}")
        assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"
        assert client.delete(f"/api/simulation/{first['simulation_id']}").status_code == 404

    def test_list_limit_validation(self, client):
        assert client.get("/api/simulation?limit=0").status_code == 422

    def test_old_simulations_are_evicted(self):
        c = make_client(max_stored_simulations=2)
        ids = [run(c, num_qubits=2000, seed=i)["simulation_id"] for i in range(3)]
        assert c.get(f"/api/simulation/{ids[0]}").status_code == 404
        assert c.get(f"/api/simulation/{ids[2]}").status_code == 200

    def test_old_keys_are_evicted(self):
        c = make_client(max_stored_keys=2)
        keys = [run(c, num_qubits=20000, seed=i)["key"]["key_id"] for i in range(3)]
        listed = [k["key_id"] for k in c.get("/api/encryption/keys").json()["keys"]]
        assert listed == [keys[2], keys[1]]
        assert c.get(f"/api/encryption/keys/{keys[0]}").status_code == 404


# ------------------------------------------------------------------- attacks
class TestAttacks:
    def test_catalog(self, client):
        attacks = client.get("/api/attacks").json()["attacks"]
        ir = next(a for a in attacks if a["name"] == "intercept_resend")
        assert {p["name"] for p in ir["parameters"]} == {"interception_probability", "eve_basis"}
        assert next(p for p in ir["parameters"] if p["name"] == "interception_probability")["default"] == 1.0
        assert ir["default_expected_qber"] == 0.25 and "intercept" in ir["description"].lower()

    def test_validate(self, client):
        ok = client.post("/api/attacks/validate", json={**EVE, "parameters": {"interception_probability": 0.4, "eve_basis": 1}})
        assert ok.status_code == 200
        assert ok.json() == {
            "valid": True, "name": "intercept_resend", "enabled": True,
            "parameters": {"interception_probability": 0.4, "eve_basis": "diagonal"}, "expected_qber": 0.1,
        }

    @pytest.mark.parametrize("cfg", [{"name": "nope"}, {**EVE, "parameters": {"interception_probability": -1}}, {"name": ""}])
    def test_validate_rejects(self, client, cfg):
        assert client.post("/api/attacks/validate", json=cfg).status_code == 422


# ------------------------------------------------------------------ security
class TestSecurity:
    def test_thresholds(self, client):
        t = client.get("/api/security/thresholds").json()
        assert t["abort_threshold"] == 0.11 and t["default_confidence"] == 0.99

    def test_analyze_stored_simulation_matches_embedded_report(self, client):
        sim = run(client, attacks=[{**EVE, "parameters": {"interception_probability": 0.2}}], num_qubits=60000)
        resp = client.post("/api/security/analyze", json={"simulation_id": sim["simulation_id"]})
        assert resp.status_code == 200 and resp.json() == sim["security"]

    def test_analyze_uses_the_simulations_baseline_unless_overridden(self, client):
        sim = run(client, num_qubits=100000, channel={"noise": [{"type": "depolarizing", "qber": 0.04}]})
        sid = sim["simulation_id"]
        assert client.post("/api/security/analyze", json={"simulation_id": sid}).json()["eavesdropping_suspected"] is False
        override = client.post("/api/security/analyze", json={"simulation_id": sid, "settings": {"expected_noise_qber": 0.0}})
        assert override.json()["eavesdropping_suspected"] is True

    def test_analyze_raw_samples(self, client):
        clean = client.post("/api/security/analyze", json={"alice_sample": "01" * 2000, "bob_sample": "01" * 2000})
        assert clean.json()["status"] == "secure" and clean.json()["qber"] == 0.0
        bad = client.post("/api/security/analyze", json={"alice_sample": "0" * 1000, "bob_sample": "1" * 250 + "0" * 750})
        assert bad.json()["status"] == "insecure" and bad.json()["qber"] == 0.25
        assert bad.json()["eavesdropping_suspected"] and bad.json()["estimated_interception_fraction"] == pytest.approx(1.0, abs=0.02)

    def test_analyze_small_sample_is_inconclusive(self, client):
        resp = client.post("/api/security/analyze", json={"alice_sample": "0" * 50, "bob_sample": "0" * 50})
        assert resp.json()["status"] == "inconclusive"

    def test_custom_settings(self, client):
        body = {"alice_sample": "0" * 4000, "bob_sample": "1" * 200 + "0" * 3800}  # 5% errors
        assert client.post("/api/security/analyze", json=body).json()["status"] == "secure"
        strict = client.post("/api/security/analyze", json={**body, "settings": {"abort_threshold": 0.02}})
        assert strict.json()["status"] == "insecure" and strict.json()["abort_threshold"] == 0.02

    def test_qber_endpoint(self, client):
        resp = client.post(
            "/api/security/qber",
            json={"alice_sample": "0" * 1000, "bob_sample": "1" * 100 + "0" * 900, "settings": {"confidence": 0.95}},
        )
        q = resp.json()
        assert resp.status_code == 200 and q["num_errors"] == 100 and q["qber"] == 0.1 and q["confidence"] == 0.95
        assert q["ci_low"] < 0.1 < q["ci_high"] <= q["upper_bound"]
        sim = run(client)
        assert client.post("/api/security/qber", json={"simulation_id": sim["simulation_id"]}).json() == sim["qber"]

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"alice_sample": "01"},
            {"simulation_id": "x", "alice_sample": "01", "bob_sample": "01"},
            {"alice_sample": "01", "bob_sample": "011"},
            {"alice_sample": "02", "bob_sample": "01"},
            {"alice_sample": "", "bob_sample": ""},
            {"alice_sample": "01", "bob_sample": "01", "settings": {"confidence": 1}},
        ],
    )
    def test_invalid_requests(self, client, body):
        assert client.post("/api/security/analyze", json=body).status_code == 422
        assert client.post("/api/security/qber", json=body).status_code == 422

    def test_unknown_simulation(self, client):
        for path in ("analyze", "qber"):
            resp = client.post(f"/api/security/{path}", json={"simulation_id": "nope"})
            assert resp.status_code == 404 and resp.json()["error"]["code"] == "not_found"

    def test_empty_sample_in_a_stored_simulation(self, client):
        sim = run(client, num_qubits=2000, sample_fraction=0.0)
        resp = client.post("/api/security/analyze", json={"simulation_id": sim["simulation_id"]})
        assert resp.status_code == 422 and "empty" in resp.json()["error"]["message"]

    def test_key_validation(self, client):
        key_id = run(client, num_qubits=60000)["key"]["key_id"]
        v = client.get(f"/api/security/keys/{key_id}/validation").json()
        assert v["key_id"] == key_id and v["valid"] and v["keys_match"] and v["hash_match"]
        assert v["num_mismatches"] == 0 and v["alice_length"] == v["bob_length"]
        assert client.get("/api/security/keys/missing/validation").status_code == 404


# ---------------------------------------------------------------- encryption
class TestEncryption:
    @pytest.fixture
    def key_id(self, client):
        return run(client, num_qubits=60000)["key"]["key_id"]

    def test_alice_to_bob_roundtrip(self, client, key_id):
        enc = client.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": "meet at the bridge ✓", "associated_data": "msg-1", "context": "chat"})
        assert enc.status_code == 200
        body = enc.json()
        assert body["party"] == "alice" and body["security_level_bits"] == 256 and body["salt"]
        assert "meet" not in str(body["message"])
        dec = client.post("/api/encryption/decrypt", json={"key_id": key_id, "message": body["message"], "salt": body["salt"], "context": "chat"})
        assert dec.status_code == 200
        out = dec.json()
        assert out["plaintext"] == "meet at the bridge ✓" and out["party"] == "bob"
        assert base64.b64decode(out["plaintext_b64"]).decode() == "meet at the bridge ✓"

    def test_each_encryption_is_different(self, client, key_id):
        a = client.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": "same"}).json()
        b = client.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": "same"}).json()
        assert a["salt"] != b["salt"] and a["message"]["ciphertext"] != b["message"]["ciphertext"]

    def test_both_parties_hold_the_same_key(self, client, key_id):
        enc = client.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": "hi", "party": "bob"}).json()
        dec = client.post("/api/encryption/decrypt", json={"key_id": key_id, "message": enc["message"], "salt": enc["salt"], "party": "alice"})
        assert dec.json()["plaintext"] == "hi"

    def test_empty_plaintext(self, client, key_id):
        enc = client.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": ""}).json()
        dec = client.post("/api/encryption/decrypt", json={"key_id": key_id, "message": enc["message"], "salt": enc["salt"]})
        assert dec.json()["plaintext"] == ""

    def _sealed(self, client, key_id):
        return client.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": "secret", "associated_data": "hdr", "context": "ctx"}).json()

    def _decrypt(self, client, key_id, sealed, **override):
        req = {"key_id": key_id, "message": sealed["message"], "salt": sealed["salt"], "context": "ctx", **override}
        return client.post("/api/encryption/decrypt", json=req)

    def test_wrong_context_salt_or_key_fails(self, client, key_id):
        sealed = self._sealed(client, key_id)
        assert self._decrypt(client, key_id, sealed).status_code == 200
        for bad in (
            self._decrypt(client, key_id, sealed, context="other"),
            self._decrypt(client, key_id, sealed, salt=base64.b64encode(b"x" * 32).decode()),
            self._decrypt(client, run(client, num_qubits=60000, seed=2)["key"]["key_id"], sealed),
        ):
            assert bad.status_code == 400 and bad.json()["error"]["code"] == "decryption_failed"

    @pytest.mark.parametrize("field", ["ciphertext", "nonce", "associated_data"])
    def test_tampering_is_detected(self, client, key_id, field):
        sealed = self._sealed(client, key_id)
        raw = bytearray(base64.b64decode(sealed["message"][field]))
        raw[0] ^= 1
        sealed["message"][field] = base64.b64encode(bytes(raw)).decode()
        resp = self._decrypt(client, key_id, sealed)
        assert resp.status_code == 400 and resp.json()["error"]["code"] == "decryption_failed"

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda r: r.update(salt="***"),
            lambda r: r.update(salt=""),
            lambda r: r["message"].update(nonce="AAAA"),
            lambda r: r["message"].update(ciphertext="AAAA"),
            lambda r: r["message"].update(ciphertext="not base64!"),
            lambda r: r.pop("message"),
        ],
    )
    def test_malformed_messages_are_422(self, client, key_id, mutate):
        sealed = self._sealed(client, key_id)
        req = {"key_id": key_id, "message": dict(sealed["message"]), "salt": sealed["salt"], "context": "ctx"}
        mutate(req)
        assert client.post("/api/encryption/decrypt", json=req).status_code == 422

    def test_unknown_key(self, client):
        assert client.post("/api/encryption/encrypt", json={"key_id": "nope", "plaintext": "x"}).status_code == 404
        msg = {"nonce": base64.b64encode(bytes(12)).decode(), "ciphertext": base64.b64encode(bytes(16)).decode()}
        assert client.post("/api/encryption/decrypt", json={"key_id": "nope", "message": msg, "salt": "AAAA"}).status_code == 404

    def test_plaintext_size_limit(self):
        c = make_client(max_plaintext_bytes=100)
        key_id = run(c, num_qubits=40000)["key"]["key_id"]
        assert c.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": "x" * 100}).status_code == 200
        big = c.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": "x" * 101})
        assert big.status_code == 413 and big.json()["error"]["code"] == "payload_too_large"
        assert c.post("/api/encryption/encrypt", json={"key_id": key_id, "plaintext": "é" * 51}).status_code == 413  # bytes, not characters

    def test_key_too_short_for_encryption(self, client):
        short = np.random.default_rng(0).integers(0, 2, 64, dtype=np.uint8)
        client.app.state.container.key_store.put(
            KeyResult(
                status=KeyStatus.SUCCESS, reasons=(), num_qubits=1, raw_key_length=64, security=None,
                reconciliation=None, verification_passed=True, leaked_bits=0,
                alice_key=short, bob_key=short.copy(), key_id="short",
            )
        )
        resp = client.post("/api/encryption/encrypt", json={"key_id": "short", "plaintext": "x"})
        assert resp.status_code == 422 and "128" in resp.json()["error"]["message"]

    def test_key_management(self, client):
        first, second = (run(client, num_qubits=40000, seed=s)["key"]["key_id"] for s in (1, 2))
        listed = client.get("/api/encryption/keys").json()["keys"]
        assert [k["key_id"] for k in listed] == [second, first]
        info = client.get(f"/api/encryption/keys/{first}").json()
        assert info["security_level_bits"] == 256 and info["final_key_length"] > 128 and "key" not in info
        assert client.delete(f"/api/encryption/keys/{first}").status_code == 204
        assert client.get(f"/api/encryption/keys/{first}").status_code == 404
        assert client.delete(f"/api/encryption/keys/{first}").status_code == 404
        assert client.post("/api/encryption/encrypt", json={"key_id": first, "plaintext": "x"}).status_code == 404

    def test_eve_never_yields_a_usable_key(self, client):
        sim = run(client, attacks=[EVE])
        assert sim["key"]["key_id"] is None and client.get("/api/encryption/keys").json()["keys"] == []
