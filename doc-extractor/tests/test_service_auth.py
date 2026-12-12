import base64
import hashlib
import json
import os
import random
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import service_auth  # noqa: E402
from service_auth import ServiceTokenVerifier, dev_token  # noqa: E402

ISSUER = "https://kubernetes.default.svc.cluster.local"
NAMESPACE = "truckmoov"
DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


def _probable_prime(bits, rng):
    while True:
        candidate = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if all(pow(a, candidate - 1, candidate) == 1 for a in (2, 3, 5, 7, 11, 13, 17, 19, 23)):
            return candidate


def _key(seed):
    rng = random.Random(seed)
    e = 65537
    while True:
        p, q = _probable_prime(512, rng), _probable_prime(512, rng)
        phi = (p - 1) * (q - 1)
        if p != q and phi % e:
            return p * q, e, pow(e, -1, phi)


KEY = _key(1)
OTHER_KEY = _key(2)


def _b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _int_b64(value):
    return _b64(value.to_bytes((value.bit_length() + 7) // 8, "big"))


def _sign(claims, key=KEY, kid="k1", alg="RS256"):
    n, _, d = key
    header = _b64(json.dumps({"alg": alg, "kid": kid}).encode())
    payload = _b64(json.dumps(claims).encode())
    size = (n.bit_length() + 7) // 8
    digest = DIGEST_INFO + hashlib.sha256(f"{header}.{payload}".encode()).digest()
    encoded = b"\x00\x01" + b"\xff" * (size - len(digest) - 3) + b"\x00" + digest
    signature = pow(int.from_bytes(encoded, "big"), d, n).to_bytes(size, "big")
    return f"{header}.{payload}.{_b64(signature)}"


def _claims(**overrides):
    claims = {
        "iss": ISSUER,
        "sub": f"system:serviceaccount:{NAMESPACE}:auth",
        "aud": ["doc-extractor"],
        "exp": int(time.time()) + 600,
    }
    claims.update(overrides)
    return claims


@pytest.fixture
def verifier(monkeypatch):
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    n, e, _ = KEY
    jwk = {"kty": "RSA", "kid": "k1", "n": _int_b64(n), "e": _int_b64(e)}
    return ServiceTokenVerifier(
        "doc-extractor", frozenset({"auth"}), cluster_keys=lambda: (ISSUER, NAMESPACE, [jwk])
    )


class TestClusterTokens:
    def test_accepts_a_token_auth_minted_for_this_service(self, verifier):
        assert verifier.verify(_sign(_claims())) == "auth"

    def test_rejects_a_token_for_another_audience(self, verifier):
        assert verifier.verify(_sign(_claims(aud=["fleet"]))) is None

    def test_rejects_a_service_that_is_not_allowed(self, verifier):
        assert verifier.verify(_sign(_claims(sub=f"system:serviceaccount:{NAMESPACE}:fleet"))) is None

    def test_rejects_a_service_account_from_another_namespace(self, verifier):
        assert verifier.verify(_sign(_claims(sub="system:serviceaccount:default:auth"))) is None

    def test_rejects_an_expired_token(self, verifier):
        assert verifier.verify(_sign(_claims(exp=int(time.time()) - 1))) is None

    def test_rejects_a_token_from_another_issuer(self, verifier):
        assert verifier.verify(_sign(_claims(iss="https://elsewhere"))) is None

    def test_rejects_a_token_signed_with_another_key(self, verifier):
        assert verifier.verify(_sign(_claims(), key=OTHER_KEY)) is None

    def test_rejects_a_token_with_an_unknown_key_id(self, verifier):
        assert verifier.verify(_sign(_claims(), kid="k2")) is None

    def test_rejects_an_unsigned_token(self, verifier):
        header, payload, _ = _sign(_claims()).split(".")
        assert verifier.verify(f"{header}.{payload}.") is None

    def test_rejects_a_tampered_payload(self, verifier):
        header, _, signature = _sign(_claims()).split(".")
        forged = _b64(json.dumps(_claims(sub=f"system:serviceaccount:{NAMESPACE}:auth", exp=2**40)).encode())
        assert verifier.verify(f"{header}.{forged}.{signature}") is None

    def test_refuses_a_dev_token_inside_the_cluster(self, monkeypatch):
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
        verifier = ServiceTokenVerifier("doc-extractor", frozenset({"auth"}), dev_secret="s3cret")
        assert verifier.verify(dev_token("s3cret", "auth", "doc-extractor")) is None

    def test_refuses_everything_while_the_keys_are_unavailable(self, monkeypatch):
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")

        def unavailable():
            raise OSError("no api server")

        verifier = ServiceTokenVerifier("doc-extractor", frozenset({"auth"}), cluster_keys=unavailable)
        assert verifier.verify(_sign(_claims())) is None


class TestDevTokens:
    def test_accepts_a_dev_token_outside_the_cluster(self, monkeypatch):
        monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
        verifier = ServiceTokenVerifier("doc-extractor", frozenset({"auth"}), dev_secret="s3cret")
        assert verifier.verify(dev_token("s3cret", "auth", "doc-extractor")) == "auth"

    def test_rejects_an_expired_dev_token(self, monkeypatch):
        monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
        verifier = ServiceTokenVerifier("doc-extractor", frozenset({"auth"}), dev_secret="s3cret")
        assert verifier.verify(dev_token("s3cret", "auth", "doc-extractor", ttl=-1)) is None


def test_rs256_rejects_a_signature_of_the_wrong_length():
    n, e, _ = KEY
    assert not service_auth.rs256_valid(b"x", b"\x01", n, e)
