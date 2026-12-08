import base64
import hashlib
import hmac
import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from auth import (
    KEY_MAX_AGE_SECONDS,
    KEY_RETRY_SECONDS,
    AuthFailure,
    ServiceTokenVerifier,
    presented_token,
)

AUDIENCE = "doc-extractor"
CALLER = "auth"
ISSUER = "https://kubernetes.default.svc.cluster.local"
DEV_SECRET = "test-dev-secret"

# A test-only RSA key. It signs the fixtures below and protects nothing.
RSA_N = (
    "ALt9I_11YMQZJrMxRpO8kOhXGqq4mHso_sJH_szA_WL9ucO8mzHetfWRwrs9HSw7IJvYwkumr4yw"
    "TwKwKb3PwDHKdBMLccW1Rsd_NXMfPDWNb38ZjBHlsi_FmMnUyxuFEl-MnK2br_W0hwgXT1I9VLrK"
    "2elcl2YD0BvyXDxHaIlwGxei2UZtH6cImVYwVH0XQJkJEVoRqPnUlN7LVdSkD_1xpr7sFpeKbfzaw"
    "tlwpbUYChWIte45ipUPSuq4lONf6HsX8LLLSYUQOunO8nc-dZYK_8neNAf5VkKYNrguoYaQvMOU8Q"
    "AlEkcW3RHGrhBsTycCAboySzSkI7V_wOVsoa0"
)
RSA_E = "AQAB"
RSA_D = (
    "U6oTLl57sOY8U8hQY0rJKzT7bGV1fbgcfxvbgwk3yT3J8KOwaX-lmRDTYfRymTNFaOZARbv7KH_"
    "gsiVkaxRTAqUCSSFZQs2S6SFF-7pbhtY3g_MlgzMJ4bF-bcpsXDp0qXi4zevkiHNnsl-cgOlnbvdo"
    "aG9uDBL1ghMTv75p0rITmWXD5yYq0Djbl9Tzscs7qLEiQwDXsuJM5BYaMPJ6E8bTtiPkhbFcekszIW"
    "UlB5AQoCT_Gxt-dJ8X9aK2qYEjKG49YeEKtiDM3ahlqkrk8ZBZjsR1Au3EZ2_4FgvwJGaqkS1zyg2v"
    "DzXH5b2ubNlkUqI6vAmJvParwGBFM_BgzQ"
)

_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


def b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


def b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def dev_token(
    caller: str = CALLER,
    audience: str = AUDIENCE,
    secret: str = DEV_SECRET,
    expires_in: int = 3600,
    issuer: str = "truckmoov-dev",
) -> str:
    payload = {
        "iss": issuer,
        "sub": f"system:serviceaccount:dev:{caller}",
        "aud": [audience],
        "exp": int(time.time()) + expires_in,
    }
    encoded = b64encode(json.dumps(payload, separators=(",", ":")).encode())
    signature = hmac.new(secret.encode(), encoded.encode(), hashlib.sha256).digest()
    return f"{encoded}.{b64encode(signature)}"


def cluster_token(
    caller: str = CALLER,
    audience: str = AUDIENCE,
    namespace: str = "truckmoov",
    expires_in: int = 3600,
    kid: str = "k1",
    not_before_in: int = 0,
) -> str:
    header = b64encode(json.dumps({"alg": "RS256", "kid": kid}).encode())
    payload = b64encode(
        json.dumps(
            {
                "iss": ISSUER,
                "sub": f"system:serviceaccount:{namespace}:{caller}",
                "aud": [audience],
                "exp": int(time.time()) + expires_in,
                "nbf": int(time.time()) + not_before_in,
            },
            separators=(",", ":"),
        ).encode()
    )
    signing_input = f"{header}.{payload}".encode()
    digest = hashlib.sha256(signing_input).digest()
    width = (int.from_bytes(b64decode(RSA_N), "big").bit_length() + 7) // 8
    padding = width - 3 - len(_SHA256_DIGEST_INFO) - len(digest)
    encoded_message = (
        b"\x00\x01"
        + b"\xff" * padding
        + b"\x00"
        + _SHA256_DIGEST_INFO
        + digest
    )
    modulus = int.from_bytes(b64decode(RSA_N), "big")
    private = int.from_bytes(b64decode(RSA_D), "big")
    signature = pow(int.from_bytes(encoded_message, "big"), private, modulus)
    return f"{header}.{payload}.{b64encode(signature.to_bytes(width, 'big'))}"


def cluster_verifier(namespace: str = "truckmoov") -> ServiceTokenVerifier:
    def source() -> tuple[str, list[dict]]:
        return ISSUER, [{"kid": "k1", "kty": "RSA", "n": RSA_N, "e": RSA_E}]

    return ServiceTokenVerifier(
        AUDIENCE,
        CALLER,
        dev_secret="",
        namespace=namespace,
        key_source=source,
        in_cluster=False,
    )


class FakeClock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


def dev_verifier() -> ServiceTokenVerifier:
    return ServiceTokenVerifier(
        AUDIENCE, CALLER, dev_secret=DEV_SECRET, in_cluster=False
    )


class TestClusterTokens:
    def test_names_the_calling_service(self):
        assert cluster_verifier().verify(cluster_token()) == CALLER

    def test_refuses_a_token_addressed_to_another_service(self):
        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(cluster_token(audience="notification"))
        assert failure.value.status == 403

    def test_refuses_another_caller(self):
        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(cluster_token(caller="dispatch"))
        assert failure.value.status == 403

    def test_refuses_a_service_account_from_another_namespace(self):
        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(cluster_token(namespace="sandbox"))
        assert failure.value.status == 403

    def test_refuses_an_expired_token(self):
        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(cluster_token(expires_in=-60))
        assert failure.value.status == 401

    def test_refuses_an_unknown_key(self):
        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(cluster_token(kid="k9"))
        assert failure.value.status == 401

    def test_refuses_a_tampered_signature(self):
        token = cluster_token()
        header, payload, signature = token.split(".")
        tampered = signature[:-2] + ("AA" if signature[-2:] != "AA" else "BB")
        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(f"{header}.{payload}.{tampered}")
        assert failure.value.status == 401

    def test_refuses_a_malformed_token(self):
        for token in ("a.b.c", "not-a-token", "", None):
            with pytest.raises(AuthFailure) as failure:
                cluster_verifier().verify(token)
            assert failure.value.status == 401

    def test_refuses_every_cluster_token_when_this_pod_has_no_namespace(self):
        verifier = cluster_verifier(namespace="")
        with pytest.raises(AuthFailure):
            verifier.verify(cluster_token())


class TestDevelopmentTokens:
    def test_names_a_valid_caller(self):
        assert dev_verifier().verify(dev_token()) == CALLER

    def test_refuses_no_token(self):
        with pytest.raises(AuthFailure) as failure:
            dev_verifier().verify(None)
        assert failure.value.status == 401

    def test_refuses_a_malformed_token(self):
        with pytest.raises(AuthFailure) as failure:
            dev_verifier().verify("not.a.token")
        assert failure.value.status == 401

    def test_refuses_a_bad_signature(self):
        with pytest.raises(AuthFailure) as failure:
            dev_verifier().verify(dev_token(secret="another-secret"))
        assert failure.value.status == 401

    def test_refuses_a_wrong_audience(self):
        with pytest.raises(AuthFailure) as failure:
            dev_verifier().verify(dev_token(audience="fleet"))
        assert failure.value.status == 403

    def test_refuses_a_wrong_caller(self):
        with pytest.raises(AuthFailure) as failure:
            dev_verifier().verify(dev_token(caller="dispatch"))
        assert failure.value.status == 403

    def test_refuses_a_dev_token_inside_the_cluster(self):
        verifier = ServiceTokenVerifier(
            AUDIENCE,
            CALLER,
            dev_secret=DEV_SECRET,
            namespace="truckmoov",
            key_source=lambda: (ISSUER, []),
            in_cluster=True,
        )
        with pytest.raises(AuthFailure) as failure:
            verifier.verify(dev_token())
        assert failure.value.status == 401


class TestAlgorithmAndClaims:
    def test_refuses_an_algorithm_of_none(self):
        header = b64encode(json.dumps({"alg": "none", "kid": "k1"}).encode())
        payload = b64encode(
            json.dumps(
                {
                    "iss": ISSUER,
                    "sub": f"system:serviceaccount:truckmoov:{CALLER}",
                    "aud": [AUDIENCE],
                    "exp": int(time.time()) + 3600,
                }
            ).encode()
        )

        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(f"{header}.{payload}.")
        assert failure.value.status == 401

    def test_refuses_a_token_with_no_key_id(self):
        header = b64encode(json.dumps({"alg": "RS256"}).encode())
        token = cluster_token()
        _, payload, signature = token.split(".")

        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(f"{header}.{payload}.{signature}")
        assert failure.value.status == 401

    def test_refuses_a_token_that_is_not_valid_yet(self):
        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(cluster_token(not_before_in=120))
        assert failure.value.status == 401

    def test_refuses_an_hs256_token_signed_with_the_published_modulus(self):
        # The classic algorithm-confusion token: HMAC keyed with the RSA modulus.
        header = b64encode(json.dumps({"alg": "HS256", "kid": "k1"}).encode())
        payload = b64encode(
            json.dumps(
                {
                    "iss": ISSUER,
                    "sub": f"system:serviceaccount:truckmoov:{CALLER}",
                    "aud": [AUDIENCE],
                    "exp": int(time.time()) + 3600,
                }
            ).encode()
        )
        signature = hmac.new(
            b64decode(RSA_N), f"{header}.{payload}".encode(), hashlib.sha256
        ).digest()

        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(f"{header}.{payload}.{b64encode(signature)}")
        assert failure.value.status == 401

    def test_accepts_a_token_inside_the_clock_skew_leeway(self, monkeypatch):
        monkeypatch.setattr("config.TOKEN_LEEWAY_SECONDS", 30.0)

        assert cluster_verifier().verify(cluster_token(expires_in=-5)) == CALLER

    def test_refuses_a_token_past_the_clock_skew_leeway(self, monkeypatch):
        monkeypatch.setattr("config.TOKEN_LEEWAY_SECONDS", 30.0)

        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(cluster_token(expires_in=-600))
        assert failure.value.status == 401

    def test_the_leeway_is_configurable(self, monkeypatch):
        monkeypatch.setattr("config.TOKEN_LEEWAY_SECONDS", 0.0)

        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(cluster_token(expires_in=-5))
        assert failure.value.status == 401

    def test_refuses_a_token_with_a_foreign_issuer(self):
        # Signed with a key the cluster publishes, but claiming another issuer.
        # The issuer comes from the same discovery document as the keys.
        token = cluster_token()
        header, payload, _signature = token.split(".")
        claims = json.loads(b64decode(payload))
        claims["iss"] = "https://another-cluster.example"
        forged = b64encode(json.dumps(claims, separators=(",", ":")).encode())

        # Re-sign so only the issuer check can be what refuses it.
        signing_input = f"{header}.{forged}".encode()
        digest = hashlib.sha256(signing_input).digest()
        width = (int.from_bytes(b64decode(RSA_N), "big").bit_length() + 7) // 8
        padding = width - 3 - len(_SHA256_DIGEST_INFO) - len(digest)
        message = (
            b"\x00\x01" + b"\xff" * padding + b"\x00" + _SHA256_DIGEST_INFO + digest
        )
        signed = pow(
            int.from_bytes(message, "big"),
            int.from_bytes(b64decode(RSA_D), "big"),
            int.from_bytes(b64decode(RSA_N), "big"),
        )
        token = f"{header}.{forged}.{b64encode(signed.to_bytes(width, 'big'))}"

        with pytest.raises(AuthFailure) as failure:
            cluster_verifier().verify(token)
        assert failure.value.status == 401


class TestKeyRefresh:
    def keys(self, *kids: str) -> list[dict]:
        return [
            {"kid": kid, "kty": "RSA", "n": RSA_N, "e": RSA_E} for kid in kids
        ]

    def test_a_cached_key_is_not_refetched_for_every_request(self):
        clock = FakeClock()
        calls: list[int] = []

        def source() -> tuple[str, list[dict]]:
            calls.append(1)
            return ISSUER, self.keys("k1")

        verifier = ServiceTokenVerifier(
            AUDIENCE,
            CALLER,
            namespace="truckmoov",
            key_source=source,
            in_cluster=False,
            clock=clock,
        )
        for _ in range(3):
            assert verifier.verify(cluster_token()) == CALLER

        assert len(calls) == 1

    def test_a_rotated_key_is_accepted_after_the_retry_window(self):
        clock = FakeClock()
        published = self.keys("k1")

        verifier = ServiceTokenVerifier(
            AUDIENCE,
            CALLER,
            namespace="truckmoov",
            key_source=lambda: (ISSUER, published),
            in_cluster=False,
            clock=clock,
        )
        assert verifier.verify(cluster_token(kid="k1")) == CALLER

        # The cluster adds a key. A burst of requests must not refetch on every
        # one, but the new key is picked up within seconds of the rotation.
        published.append({"kid": "k2", "kty": "RSA", "n": RSA_N, "e": RSA_E})
        with pytest.raises(AuthFailure):
            verifier.verify(cluster_token(kid="k2"))

        clock.now += KEY_RETRY_SECONDS
        assert verifier.verify(cluster_token(kid="k2")) == CALLER

    def test_a_key_withdrawn_from_the_cluster_stops_being_accepted(self):
        clock = FakeClock()
        published = self.keys("k1")

        verifier = ServiceTokenVerifier(
            AUDIENCE,
            CALLER,
            namespace="truckmoov",
            key_source=lambda: (ISSUER, published),
            in_cluster=False,
            clock=clock,
        )
        assert verifier.verify(cluster_token(kid="k1")) == CALLER

        published.clear()
        clock.now += KEY_MAX_AGE_SECONDS
        with pytest.raises(AuthFailure) as failure:
            verifier.verify(cluster_token(kid="k1"))
        assert failure.value.status == 401

    def test_fails_closed_when_the_keys_cannot_be_fetched(self):
        def source() -> tuple[str, list[dict]]:
            raise OSError("the API server is unreachable")

        verifier = ServiceTokenVerifier(
            AUDIENCE,
            CALLER,
            namespace="truckmoov",
            key_source=source,
            in_cluster=False,
            clock=FakeClock(),
        )

        with pytest.raises(AuthFailure) as failure:
            verifier.verify(cluster_token())
        assert failure.value.status == 401

    def test_a_key_is_refused_once_it_cannot_be_confirmed_past_its_cache_life(self):
        clock = FakeClock()
        healthy = {"ok": True}

        def source() -> tuple[str, list[dict]]:
            if not healthy["ok"]:
                raise OSError("the API server is unreachable")
            return ISSUER, self.keys("k1")

        verifier = ServiceTokenVerifier(
            AUDIENCE,
            CALLER,
            namespace="truckmoov",
            key_source=source,
            in_cluster=False,
            clock=clock,
        )
        assert verifier.verify(cluster_token(kid="k1")) == CALLER

        healthy["ok"] = False
        clock.now += 30
        assert verifier.verify(cluster_token(kid="k1")) == CALLER

        # Past the cache's life, an unreachable key source refuses: fail closed.
        clock.now += KEY_MAX_AGE_SECONDS
        with pytest.raises(AuthFailure):
            verifier.verify(cluster_token(kid="k1"))


class TestPresentedToken:
    def test_reads_the_standard_bearer_header(self):
        token = cluster_token()

        assert presented_token({"authorization": f"Bearer {token}"}) == token

    def test_the_scheme_is_case_insensitive(self):
        assert presented_token({"authorization": "bearer abc.def"}) == "abc.def"

    def test_reads_the_custom_header(self):
        assert presented_token({"x-service-token": "abc"}) == "abc"

    def test_a_bearer_header_wins_over_the_custom_one(self):
        headers = {"authorization": "Bearer from-bearer", "x-service-token": "from-custom"}

        assert presented_token(headers) == "from-bearer"

    def test_a_non_bearer_scheme_is_not_a_token(self):
        assert presented_token({"authorization": "Basic abc"}) is None

    def test_a_bearer_with_no_token_is_not_a_token(self):
        assert presented_token({"authorization": "Bearer  "}) is None

    def test_no_header_at_all_is_no_token(self):
        assert presented_token({}) is None
        assert presented_token({"authorization": ""}) is None
