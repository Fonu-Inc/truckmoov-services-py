"""Verifies the Kubernetes service-account token a calling service presents.

In the cluster every service call carries a projected service-account token:
a short-lived JWT signed by the cluster and addressed to the service being
called. The token names the calling service in its subject, and the audience
binds it to this one, so a token taken from a call to another service cannot be
replayed here. This service accepts exactly one caller: ``auth``.

Outside the cluster the only fallback is a token signed with
``SERVICE_AUTH_DEV_SECRET``. That secret is ignored, and its tokens are
refused, whenever ``KUBERNETES_SERVICE_HOST`` is set, so a leaked development
secret cannot be used to impersonate a service in the cluster.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import ssl
import threading
import time
import urllib.request
from collections.abc import Callable

TOKEN_HEADER = "x-service-token"

DEV_ISSUER = "truckmoov-dev"
SERVICE_ACCOUNT_PREFIX = "system:serviceaccount:"
SERVICE_ACCOUNT_DIR = "/var/run/secrets/kubernetes.io/serviceaccount"
CLUSTER_API = "https://kubernetes.default.svc"

# A kid we have never seen means the cluster has rotated a key. Refetch after
# this long, not after a full cache period: a rotation must not refuse callers
# for a minute. The same window keeps a failed fetch from hammering the API
# server.
KEY_RETRY_SECONDS = 5.0
# A cached key is used for this long before it is looked up again, so a key
# withdrawn from the cluster's published set stops being accepted.
KEY_MAX_AGE_SECONDS = 600.0

# PKCS#1 v1.5 DigestInfo prefix for SHA-256.
_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


class AuthFailure(Exception):
    """A request that must not reach extraction.

    ``status`` is the HTTP status to answer with: 401 when the caller did not
    present a usable token, 403 when a valid token is addressed elsewhere or
    speaks for another service.
    """

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


KeySource = Callable[[], tuple[str, list[dict]]]
Clock = Callable[[], float]


def presented_token(headers) -> str | None:
    """The caller's token, from either header a Kubernetes client may use.

    A projected service-account token is normally sent as
    ``Authorization: Bearer``, which is what the caller already sends. The
    custom header stays accepted so a caller cannot be broken by the header
    name alone.
    """
    authorization = headers.get("authorization")
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            return value.strip()
    return headers.get(TOKEN_HEADER)


class ServiceTokenVerifier:
    """Checks a token and returns the calling service it names."""

    def __init__(
        self,
        audience: str,
        caller: str,
        dev_secret: str = "",
        namespace: str | None = None,
        key_source: KeySource | None = None,
        in_cluster: bool | None = None,
        clock: Clock | None = None,
    ):
        self.audience = audience
        self.caller = caller
        self._in_cluster = _in_cluster() if in_cluster is None else in_cluster
        # The development secret is refused inside the cluster.
        self._dev_secret = b"" if self._in_cluster else dev_secret.strip().encode()

        if namespace is not None:
            self._namespace = namespace
        elif self._in_cluster:
            self._namespace = _read_namespace()
        else:
            self._namespace = ""

        if key_source is not None:
            self._key_source: KeySource | None = key_source
        elif self._in_cluster:
            self._key_source = _fetch_cluster_keys
        else:
            self._key_source = None

        self._keys: dict[str, dict] = {}
        self._issuer = ""
        self._last_attempt = 0.0
        self._last_success = 0.0
        self._clock: Clock = clock or time.monotonic
        self._lock = threading.Lock()

    def verify(self, token: str | None) -> str:
        """The caller named by ``token``, or an AuthFailure."""
        parts = (token or "").strip().split(".")

        if len(parts) == 3 and self._key_source is not None:
            return self._caller(self._verify_cluster(parts), require_namespace=True)

        if len(parts) == 2 and self._dev_secret:
            return self._caller(self._verify_dev(parts), require_namespace=False)

        raise AuthFailure(401, "Unauthorised")

    def _verify_cluster(self, parts: list[str]) -> dict:
        header = _json_segment(parts[0])
        if not isinstance(header, dict) or header.get("alg") != "RS256":
            raise AuthFailure(401, "Unauthorised")
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise AuthFailure(401, "Unauthorised")

        key, issuer = self._key_for(kid)
        if key is None or not issuer:
            raise AuthFailure(401, "Unauthorised")

        try:
            signature = _b64url_decode(parts[2])
        except ValueError as error:
            raise AuthFailure(401, "Unauthorised") from error

        if not _verify_rs256(f"{parts[0]}.{parts[1]}".encode(), signature, key):
            raise AuthFailure(401, "Unauthorised")

        payload = _json_segment(parts[1])
        if not isinstance(payload, dict) or payload.get("iss") != issuer:
            raise AuthFailure(401, "Unauthorised")
        return payload

    def _verify_dev(self, parts: list[str]) -> dict:
        expected = _b64url_encode(
            hmac.new(self._dev_secret, parts[0].encode(), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(parts[1], expected):
            raise AuthFailure(401, "Unauthorised")

        payload = _json_segment(parts[0])
        if not isinstance(payload, dict) or payload.get("iss") != DEV_ISSUER:
            raise AuthFailure(401, "Unauthorised")
        return payload

    def _caller(self, payload: dict, require_namespace: bool) -> str:
        now = int(time.time())

        expiry = payload.get("exp")
        if not isinstance(expiry, (int, float)) or isinstance(expiry, bool) or expiry <= now:
            raise AuthFailure(401, "Unauthorised")

        not_before = payload.get("nbf", 0)
        if isinstance(not_before, (int, float)) and not_before > now:
            raise AuthFailure(401, "Unauthorised")

        audience = payload.get("aud")
        audiences = audience if isinstance(audience, list) else [audience]
        if self.audience not in audiences:
            raise AuthFailure(403, "Forbidden")

        subject = payload.get("sub")
        if not isinstance(subject, str) or not subject.startswith(SERVICE_ACCOUNT_PREFIX):
            raise AuthFailure(401, "Unauthorised")

        namespace, separator, name = subject[len(SERVICE_ACCOUNT_PREFIX) :].partition(":")
        if not separator or not name:
            raise AuthFailure(401, "Unauthorised")

        if require_namespace and (not self._namespace or namespace != self._namespace):
            raise AuthFailure(403, "Forbidden")

        if name != self.caller:
            raise AuthFailure(403, "Forbidden")

        return name

    def _key_for(self, kid: str) -> tuple[dict | None, str]:
        with self._lock:
            now = self._clock()
            cached = self._keys.get(kid)
            if cached is not None and now - self._last_success < KEY_MAX_AGE_SECONDS:
                return cached, self._issuer

            # Unknown kid, stale key, or no key at all: refetch, but no more
            # often than the retry window so a burst of callers with a bad kid
            # cannot become a burst of requests to the API server. A key that
            # cannot be confirmed is not used, so this refuses rather than
            # trusting something stale.
            if now - self._last_attempt < KEY_RETRY_SECONDS:
                return None, ""

            self._last_attempt = now
            assert self._key_source is not None
            try:
                issuer, keys = self._key_source()
            except Exception:  # noqa: BLE001 - a key fetch failure refuses, never crashes
                return None, ""

            self._issuer = issuer
            self._last_success = now
            self._keys = {
                key["kid"]: key
                for key in keys
                if isinstance(key, dict) and key.get("kty") == "RSA" and key.get("kid")
            }
            return self._keys.get(kid), self._issuer


def _verify_rs256(signing_input: bytes, signature: bytes, key: dict) -> bool:
    try:
        modulus = int.from_bytes(_b64url_decode(str(key["n"])), "big")
        exponent = int.from_bytes(_b64url_decode(str(key["e"])), "big")
    except (KeyError, ValueError):
        return False

    if modulus <= 0 or exponent <= 0:
        return False

    width = (modulus.bit_length() + 7) // 8
    digest = hashlib.sha256(signing_input).digest()
    padding = width - 3 - len(_SHA256_DIGEST_INFO) - len(digest)
    if padding < 8:
        return False

    expected = (
        b"\x00\x01"
        + b"\xff" * padding
        + b"\x00"
        + _SHA256_DIGEST_INFO
        + digest
    )

    value = int.from_bytes(signature, "big")
    if value >= modulus:
        return False

    try:
        actual = pow(value, exponent, modulus).to_bytes(width, "big")
    except (ValueError, OverflowError):
        return False
    return hmac.compare_digest(actual, expected)


def _json_segment(segment: str):
    try:
        return json.loads(_b64url_decode(segment))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _b64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


def _in_cluster() -> bool:
    return bool(os.getenv("KUBERNETES_SERVICE_HOST"))


def _read_namespace() -> str:
    try:
        with open(f"{SERVICE_ACCOUNT_DIR}/namespace", encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return ""


def _fetch_cluster_keys() -> tuple[str, list[dict]]:
    """Reads the issuer and signing keys the API server publishes."""
    token = _read_file(f"{SERVICE_ACCOUNT_DIR}/token")
    ca_file = f"{SERVICE_ACCOUNT_DIR}/ca.crt"
    context = ssl.create_default_context(cafile=ca_file)

    discovery = _get_json(f"{CLUSTER_API}/.well-known/openid-configuration", token, context)
    published = _get_json(f"{CLUSTER_API}/openid/v1/jwks", token, context)
    return str(discovery["issuer"]), list(published.get("keys") or [])


def _read_file(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read().strip()


def _get_json(url: str, token: str, context: ssl.SSLContext) -> dict:
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request, timeout=5, context=context) as response:
        return json.loads(response.read())
