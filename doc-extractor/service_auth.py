"""Checks the Kubernetes service account token a calling service presents.

Mirrors ServiceTokenVerifier in services-ts: in the cluster the caller sends a
projected token bound to this service's audience, signed by the API server and
verified against the keys it publishes. Outside the cluster a dev token signed
with SERVICE_AUTH_DEV_SECRET stands in, and is refused inside it.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import ssl
import threading
import time
import urllib.request
from typing import Callable

logger = logging.getLogger(__name__)

SERVICE_TOKEN_HEADER = "x-service-token"
SERVICE_ACCOUNT_PREFIX = "system:serviceaccount:"
DEV_ISSUER = "truckmoov-dev"
CLUSTER_API = "https://kubernetes.default.svc"
SERVICE_ACCOUNT_DIR = "/var/run/secrets/kubernetes.io/serviceaccount"
KEY_REFRESH_SECONDS = 60
KEY_RETRY_SECONDS = 5

# DER prefix of a SHA-256 DigestInfo, RFC 8017 section 9.2.
_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")

ClusterKeys = tuple[str, str, list[dict]]


def in_cluster() -> bool:
    return bool(os.getenv("KUBERNETES_SERVICE_HOST"))


def _b64decode(segment: str) -> bytes:
    return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _json(segment: str) -> dict | None:
    try:
        value = json.loads(_b64decode(segment))
    except (ValueError, UnicodeDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _int(segment: str) -> int:
    return int.from_bytes(_b64decode(segment), "big")


def rs256_valid(signing_input: bytes, signature: bytes, n: int, e: int) -> bool:
    """RSASSA-PKCS1-v1_5 with SHA-256, compared against the full expected encoding."""
    size = (n.bit_length() + 7) // 8
    if len(signature) != size:
        return False
    value = int.from_bytes(signature, "big")
    if value >= n:
        return False
    encoded = pow(value, e, n).to_bytes(size, "big")
    digest = _SHA256_DIGEST_INFO + hashlib.sha256(signing_input).digest()
    padding = size - len(digest) - 3
    if padding < 8:
        return False
    expected = b"\x00\x01" + b"\xff" * padding + b"\x00" + digest
    return hmac.compare_digest(encoded, expected)


def dev_token(secret: str, caller: str, audience: str, ttl: int = 300) -> str:
    payload = _b64encode(
        json.dumps(
            {
                "iss": DEV_ISSUER,
                "sub": f"{SERVICE_ACCOUNT_PREFIX}dev:{caller}",
                "aud": [audience],
                "exp": int(time.time()) + ttl,
            }
        ).encode()
    )
    return f"{payload}.{_hmac(secret, payload)}"


def _hmac(secret: str, value: str) -> str:
    return _b64encode(hmac.new(secret.encode(), value.encode(), hashlib.sha256).digest())


def fetch_cluster_keys() -> ClusterKeys:
    with open(os.path.join(SERVICE_ACCOUNT_DIR, "token")) as handle:
        token = handle.read().strip()
    with open(os.path.join(SERVICE_ACCOUNT_DIR, "namespace")) as handle:
        namespace = handle.read().strip()
    context = ssl.create_default_context(cafile=os.path.join(SERVICE_ACCOUNT_DIR, "ca.crt"))

    def get(path: str) -> dict:
        request = urllib.request.Request(
            f"{CLUSTER_API}{path}", headers={"authorization": f"Bearer {token}"}
        )
        with urllib.request.urlopen(request, context=context, timeout=5) as response:
            return json.loads(response.read())

    issuer = get("/.well-known/openid-configuration")["issuer"]
    return issuer, namespace, get("/openid/v1/jwks")["keys"]


class ServiceTokenVerifier:
    def __init__(
        self,
        audience: str,
        allowed_callers: frozenset[str],
        dev_secret: str = "",
        cluster_keys: Callable[[], ClusterKeys] | None = None,
    ):
        self._audience = audience
        self._allowed = allowed_callers
        # A leaked dev secret must not impersonate a service in the cluster.
        self._dev_secret = "" if in_cluster() else dev_secret.strip()
        self._cluster_keys = cluster_keys
        self._keys: dict[str, tuple[int, int]] = {}
        self._issuer = ""
        self._namespace = ""
        self._fetched_at = float("-inf")
        self._lock = threading.Lock()

    def verify(self, token: str | None) -> str | None:
        """The calling service's name when the token is valid and it may call."""
        parts = (token or "").strip().split(".")
        if len(parts) == 3 and self._cluster_keys:
            claims = self._verify_cluster(parts)
            return self._caller(claims, self._namespace) if claims else None
        if len(parts) == 2 and self._dev_secret:
            if not hmac.compare_digest(parts[1].encode(), _hmac(self._dev_secret, parts[0]).encode()):
                return None
            claims = _json(parts[0])
            if claims and claims.get("iss") == DEV_ISSUER:
                return self._caller(claims, "dev")
        return None

    def _verify_cluster(self, parts: list[str]) -> dict | None:
        header = _json(parts[0])
        if not header or header.get("alg") != "RS256":
            return None
        key = self._key_for(str(header.get("kid", "")))
        if key is None:
            return None
        try:
            signature = _b64decode(parts[2])
        except ValueError:
            return None
        if not rs256_valid(f"{parts[0]}.{parts[1]}".encode(), signature, *key):
            return None
        claims = _json(parts[1])
        return claims if claims and claims.get("iss") == self._issuer else None

    def _key_for(self, kid: str) -> tuple[int, int] | None:
        with self._lock:
            if kid not in self._keys and time.monotonic() - self._fetched_at >= KEY_REFRESH_SECONDS:
                self._load()
            return self._keys.get(kid)

    def _load(self) -> None:
        self._fetched_at = time.monotonic()
        try:
            issuer, namespace, keys = self._cluster_keys()
            self._keys = {
                str(key.get("kid", "")): (_int(key["n"]), _int(key["e"]))
                for key in keys
                if key.get("kty") == "RSA"
            }
            self._issuer, self._namespace = issuer, namespace
        except Exception as error:  # noqa: BLE001 - logged, retried shortly
            self._fetched_at -= KEY_REFRESH_SECONDS - KEY_RETRY_SECONDS
            logger.warning(f"service_token_keys_unavailable:{type(error).__name__}")

    def _caller(self, claims: dict, namespace: str) -> str | None:
        now = time.time()
        exp, nbf = claims.get("exp"), claims.get("nbf", 0)
        if not isinstance(exp, (int, float)) or exp <= now:
            return None
        if not isinstance(nbf, (int, float)) or nbf > now:
            return None
        audience = claims.get("aud")
        audiences = audience if isinstance(audience, list) else [audience]
        if self._audience not in audiences:
            return None
        subject = claims.get("sub")
        if not isinstance(subject, str) or not subject.startswith(SERVICE_ACCOUNT_PREFIX):
            return None
        account_namespace, _, name = subject[len(SERVICE_ACCOUNT_PREFIX) :].partition(":")
        if not namespace or account_namespace != namespace or name not in self._allowed:
            return None
        return name
