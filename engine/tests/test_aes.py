"""Phase 6 tests: core/encryption."""

import hashlib
import hmac
import json

import numpy as np
import pytest

from app.core.bb84 import BB84Protocol
from app.core.encryption import (
    AESEngine,
    DecryptionError,
    EncryptedMessage,
    KeyDerivationError,
    b64_decode,
    b64_encode,
    bits_to_bytes,
    bytes_to_bits,
    constant_time_equal,
    derive_aes_key,
    derive_key,
    ensure_bytes,
    generate_salt,
    hkdf_sha256,
    secure_random_bytes,
    security_level_bits,
)
from app.core.post_processing import KeyManager


def random_bits(n, seed=0):
    return np.random.default_rng(seed).integers(0, 2, n, dtype=np.uint8)


def reference_hkdf(ikm, length, salt, info):
    """Independent RFC 5869 implementation built only on hmac/hashlib."""
    prk = hmac.new(salt or b"\x00" * 32, ikm, hashlib.sha256).digest()
    okm, block, counter = b"", b"", 1
    while len(okm) < length:
        block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha256).digest()
        okm += block
        counter += 1
    return okm[:length]


# --------------------------------------------------------------------- utils
class TestCryptoUtils:
    def test_bits_bytes_roundtrip(self):
        bits = random_bits(64, 1)
        assert np.array_equal(bytes_to_bits(bits_to_bytes(bits)), bits)

    def test_bit_order_is_msb_first(self):
        assert bits_to_bytes([1, 0, 0, 0, 0, 0, 0, 0]) == b"\x80"
        assert bits_to_bytes([0, 0, 0, 0, 0, 0, 0, 1]) == b"\x01"
        assert bytes_to_bits(b"\xa5").tolist() == [1, 0, 1, 0, 0, 1, 0, 1]

    def test_padding_and_trim(self):
        assert bits_to_bytes([1, 1, 1]) == b"\xe0"
        assert bytes_to_bits(b"\xe0", bit_length=3).tolist() == [1, 1, 1]
        assert bits_to_bytes([]) == b""
        with pytest.raises(ValueError):
            bytes_to_bits(b"\xe0", bit_length=9)
        with pytest.raises(ValueError):
            bits_to_bytes([0, 2])

    def test_ensure_bytes(self):
        assert ensure_bytes("héllo") == "héllo".encode()
        assert ensure_bytes(bytearray(b"ab")) == b"ab"
        with pytest.raises(TypeError):
            ensure_bytes(123)

    def test_base64_strict(self):
        assert b64_decode(b64_encode(b"\x00\xffdata")) == b"\x00\xffdata"
        for bad in ("not base64!", "abc", "ab=c", "é"):
            with pytest.raises(ValueError):
                b64_decode(bad)
        with pytest.raises(TypeError):
            b64_decode(b"bytes")

    def test_random_and_compare(self):
        assert len(secure_random_bytes(16)) == 16 and secure_random_bytes(0) == b""
        assert secure_random_bytes(32) != secure_random_bytes(32)
        assert constant_time_equal(b"abc", b"abc") and not constant_time_equal(b"abc", b"abd")
        with pytest.raises(ValueError):
            secure_random_bytes(-1)


# ------------------------------------------------------------ key derivation
class TestHKDF:
    def test_rfc5869_test_case_1(self):
        okm = hkdf_sha256(
            bytes([0x0B] * 22), 42, salt=bytes(range(13)), info=bytes(range(0xF0, 0xFA))
        )
        assert okm.hex() == (
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf"
            "34007208d5b887185865"
        )

    def test_rfc5869_test_case_3_no_salt_no_info(self):
        okm = hkdf_sha256(bytes([0x0B] * 22), 42)
        assert okm.hex() == (
            "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d"
            "9d201395faa4b61a96c8"
        )

    def test_matches_independent_reference(self):
        rng = np.random.default_rng(1)
        for length in (1, 16, 32, 33, 100):
            ikm = bytes(rng.integers(0, 256, 40, dtype=np.uint8))
            salt = bytes(rng.integers(0, 256, 20, dtype=np.uint8))
            info = b"ctx" + bytes([length])
            assert hkdf_sha256(ikm, length, salt, info) == reference_hkdf(ikm, length, salt, info)

    def test_length_limits(self):
        for bad in (0, -1, 255 * 32 + 1):
            with pytest.raises(KeyDerivationError):
                hkdf_sha256(b"ikm", bad)
        assert len(hkdf_sha256(b"ikm", 255 * 32)) == 255 * 32


class TestDeriveKey:
    def test_deterministic_and_sized(self):
        key = random_bits(256)
        assert derive_key(key) == derive_key(key) and len(derive_key(key)) == 32
        assert len(derive_key(key, length=16)) == 16 and len(derive_key(key, length=64)) == 64

    def test_bit_length_is_bound_into_the_key(self):
        """Keys that pack to the same bytes (trailing zero bits) must still derive different AES keys."""
        short = np.array([1, 0, 1], dtype=np.uint8)
        padded = np.array([1, 0, 1, 0, 0, 0, 0, 0], dtype=np.uint8)
        assert bits_to_bytes(short) == bits_to_bytes(padded)
        assert derive_key(short, min_key_bits=1) != derive_key(padded, min_key_bits=1)

    def test_both_parties_derive_the_same_key(self):
        alice = random_bits(500, 3)
        bob = alice.copy()
        salt = generate_salt()
        assert derive_aes_key(alice, salt=salt, context=b"s1") == derive_aes_key(bob, salt=salt, context=b"s1")

    def test_inputs_separate_outputs(self):
        key = random_bits(256, 4)
        base = derive_key(key, salt=b"s", context=b"a")
        assert derive_key(key, salt=b"t", context=b"a") != base
        assert derive_key(key, salt=b"s", context=b"b") != base
        assert derive_key(key, salt=None, context=b"a") != base
        flipped = key.copy()
        flipped[100] ^= 1
        assert derive_key(flipped, salt=b"s", context=b"a") != base

    def test_bit_length_is_bound(self):
        key = random_bits(256, 5)
        longer = np.append(key, 0).astype(np.uint8)  # packs to the same bytes plus padding
        assert derive_key(key) != derive_key(longer)
        assert bits_to_bytes(key) == bits_to_bytes(longer)[: len(bits_to_bytes(key))]

    def test_minimum_key_length(self):
        with pytest.raises(KeyDerivationError, match="at least 128"):
            derive_key(random_bits(127))
        assert derive_key(random_bits(128))
        assert derive_key(random_bits(64), min_key_bits=64)
        with pytest.raises(ValueError):
            derive_key(random_bits(128), min_key_bits=0)

    def test_aes_key_sizes(self):
        key = random_bits(256)
        for size in (16, 24, 32):
            assert len(derive_aes_key(key, key_size=size)) == size
        with pytest.raises(KeyDerivationError):
            derive_aes_key(key, key_size=20)

    def test_salt_generation(self):
        assert len(generate_salt()) == 32 and len(generate_salt(16)) == 16
        assert generate_salt() != generate_salt()
        with pytest.raises(ValueError):
            generate_salt(0)

    def test_security_level(self):
        assert security_level_bits(256) == 256
        assert security_level_bits(100) == 100  # can't exceed the input entropy
        assert security_level_bits(10_000, 16) == 128
        with pytest.raises(ValueError):
            security_level_bits(-1)


# ----------------------------------------------------------------------- AES
KEY0 = bytes(16)
NONCE0 = bytes(12)


class TestAESKnownAnswers:
    """McGrew & Viega, GCM specification, test cases 1, 2 and 4."""

    def test_case_1_empty_plaintext(self):
        msg = AESEngine(KEY0).encrypt(b"", nonce=NONCE0)
        assert msg.body == b"" and msg.tag.hex() == "58e2fccefa7e3061367f1d57a4e7455a"

    def test_case_2_one_zero_block(self):
        msg = AESEngine(KEY0).encrypt(bytes(16), nonce=NONCE0)
        assert msg.body.hex() == "0388dace60b6a392f328c2b971b2fe78"
        assert msg.tag.hex() == "ab6e47d42cec13bdf53a67b21257bddf"

    def test_case_4_with_associated_data(self):
        key = bytes.fromhex("feffe9928665731c6d6a8f9467308308")
        nonce = bytes.fromhex("cafebabefacedbaddecaf888")
        plaintext = bytes.fromhex(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"
            "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39"
        )
        aad = bytes.fromhex("feedfacedeadbeeffeedfacedeadbeefabaddad2")
        msg = AESEngine(key).encrypt(plaintext, associated_data=aad, nonce=nonce)
        assert msg.body.hex() == (
            "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e"
            "21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091"
        )
        assert msg.tag.hex() == "5bc94fbc3221a5db94fae95ae7121a47"
        assert AESEngine(key).decrypt(msg) == plaintext


class TestAESEngine:
    def setup_method(self):
        self.engine = AESEngine(secure_random_bytes(32))

    @pytest.mark.parametrize("size", [0, 1, 15, 16, 17, 255, 10_000])
    def test_roundtrip_sizes(self, size):
        data = secure_random_bytes(size)
        msg = self.engine.encrypt(data)
        assert len(msg.ciphertext) == size + 16 and len(msg.body) == size
        assert self.engine.decrypt(msg) == data

    def test_text_roundtrip(self):
        msg = self.engine.encrypt("quantum ✓ keys")
        assert self.engine.decrypt_text(msg) == "quantum ✓ keys"

    @pytest.mark.parametrize("size", [16, 24, 32])
    def test_all_key_sizes(self, size):
        e = AESEngine(secure_random_bytes(size))
        assert e.key_size == size and e.decrypt(e.encrypt(b"hello")) == b"hello"

    def test_key_size_validation(self):
        for bad in (0, 15, 20, 33):
            with pytest.raises(ValueError):
                AESEngine(bytes(bad))

    def test_ciphertext_hides_plaintext_and_varies(self):
        a, b = self.engine.encrypt(b"same message"), self.engine.encrypt(b"same message")
        assert a.nonce != b.nonce and a.ciphertext != b.ciphertext
        assert b"same message" not in a.ciphertext

    def test_wrong_key_fails(self):
        msg = self.engine.encrypt(b"secret")
        with pytest.raises(DecryptionError):
            AESEngine(secure_random_bytes(32)).decrypt(msg)

    def test_every_kind_of_tampering_is_detected(self):
        msg = self.engine.encrypt(b"attack at dawn", associated_data=b"hdr")

        def flip(data, i):
            out = bytearray(data)
            out[i] ^= 1
            return bytes(out)

        tampered = [
            EncryptedMessage(msg.nonce, flip(msg.ciphertext, 0), msg.associated_data),  # body
            EncryptedMessage(msg.nonce, flip(msg.ciphertext, len(msg.ciphertext) - 1), msg.associated_data),  # tag
            EncryptedMessage(flip(msg.nonce, 3), msg.ciphertext, msg.associated_data),  # nonce
            EncryptedMessage(msg.nonce, msg.ciphertext, b"hdR"),  # associated data
            EncryptedMessage(msg.nonce, msg.ciphertext[:-1] + flip(msg.ciphertext[-1:], 0), msg.associated_data),  # tag byte
        ]
        for t in tampered:
            with pytest.raises(DecryptionError):
                self.engine.decrypt(t)
        assert self.engine.decrypt(msg) == b"attack at dawn"  # the original still works

    def test_associated_data_override(self):
        msg = self.engine.encrypt(b"x", associated_data=b"ctx")
        assert self.engine.decrypt(msg, associated_data=b"ctx") == b"x"
        with pytest.raises(DecryptionError):
            self.engine.decrypt(msg, associated_data=b"other")

    def test_nonces_are_unique_and_reuse_is_refused(self):
        nonces = {self.engine.encrypt(b"m").nonce for _ in range(500)}
        assert len(nonces) == 500
        fixed = bytes(range(12))
        self.engine.encrypt(b"m", nonce=fixed)
        with pytest.raises(ValueError, match="already used"):
            self.engine.encrypt(b"m", nonce=fixed)
        with pytest.raises(ValueError):
            self.engine.encrypt(b"m", nonce=b"short")

    def test_random_nonce_collision_is_skipped(self, monkeypatch):
        """If the RNG ever hands out a nonce twice, the engine must draw again rather than reuse it."""
        from app.core.encryption import aes_engine

        draws = iter([bytes(12), bytes(12), bytes(12), bytes([1] * 12)])
        monkeypatch.setattr(aes_engine, "secure_random_bytes", lambda n: next(draws))
        engine = AESEngine(bytes(32))
        first, second = engine.encrypt(b"a"), engine.encrypt(b"b")
        assert first.nonce == bytes(12) and second.nonce == bytes([1] * 12)
        assert engine.decrypt(second) == b"b"

    def test_message_validation(self):
        with pytest.raises(ValueError):
            EncryptedMessage(b"short", bytes(16))
        with pytest.raises(ValueError):
            EncryptedMessage(bytes(12), b"too short")

    def test_serialization_roundtrip(self):
        msg = self.engine.encrypt("hi", associated_data=b"meta")
        wire = json.loads(json.dumps(msg.to_dict()))
        restored = EncryptedMessage.from_dict(wire)
        assert restored == msg and self.engine.decrypt_text(restored) == "hi"

    def test_from_dict_rejects_malformed(self):
        good = self.engine.encrypt("hi").to_dict()
        with pytest.raises(ValueError, match="missing"):
            EncryptedMessage.from_dict({k: v for k, v in good.items() if k != "nonce"})
        with pytest.raises(ValueError):
            EncryptedMessage.from_dict({**good, "ciphertext": "***"})
        assert EncryptedMessage.from_dict({k: good[k] for k in ("nonce", "ciphertext")}).associated_data == b""

    def test_repr_hides_key(self):
        key = bytes.fromhex("11" * 32)
        assert "11" * 8 not in repr(AESEngine(key)) and repr(AESEngine(key)) == "AESEngine(AES-256-GCM)"


# --------------------------------------------------------------- end to end
class TestQKDToAES:
    @staticmethod
    def qkd_key(seed=1):
        result = BB84Protocol(60000, rng=seed).run()
        key = KeyManager(rng=seed).process(result)
        assert key.success
        return key

    def test_alice_encrypts_bob_decrypts(self):
        key = self.qkd_key()
        salt = generate_salt()  # public; Alice sends it along
        alice = AESEngine.from_key_bits(key.alice_key, salt=salt, context=b"session-1")
        bob = AESEngine.from_key_bits(key.bob_key, salt=salt, context=b"session-1")
        msg = alice.encrypt("meet at the bridge", associated_data=b"msg-1")
        wire = EncryptedMessage.from_dict(json.loads(json.dumps(msg.to_dict())))
        assert bob.decrypt_text(wire) == "meet at the bridge"

    def test_eavesdropper_without_the_key_cannot_decrypt(self):
        key = self.qkd_key()
        salt = generate_salt()
        msg = AESEngine.from_key_bits(key.alice_key, salt=salt).encrypt(b"secret")
        eve_guess = random_bits(key.final_length, seed=99)
        with pytest.raises(DecryptionError):
            AESEngine.from_key_bits(eve_guess, salt=salt).decrypt(msg)

    def test_one_wrong_key_bit_is_enough_to_fail(self):
        key = self.qkd_key()
        salt = generate_salt()
        msg = AESEngine.from_key_bits(key.alice_key, salt=salt).encrypt(b"secret")
        almost = key.alice_key.copy()
        almost[0] ^= 1
        with pytest.raises(DecryptionError):
            AESEngine.from_key_bits(almost, salt=salt).decrypt(msg)

    def test_different_contexts_cannot_read_each_other(self):
        key = self.qkd_key()
        msg = AESEngine.from_key_bits(key.alice_key, context=b"a->b").encrypt(b"x")
        with pytest.raises(DecryptionError):
            AESEngine.from_key_bits(key.alice_key, context=b"b->a").decrypt(msg)

    def test_short_qkd_key_is_refused(self):
        with pytest.raises(KeyDerivationError):
            AESEngine.from_key_bits(random_bits(100))

    def test_independent_sessions_get_independent_keys(self):
        k1, k2 = self.qkd_key(1), self.qkd_key(2)
        assert derive_key(k1.key) != derive_key(k2.key)
