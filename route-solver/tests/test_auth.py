from dataclasses import dataclass, field

import pytest

import config
import server


@dataclass
class _FakeCallDetails:
    method: str = "/solver.RouteSolver/SolvePDP"
    invocation_metadata: list = field(default_factory=list)


_SENTINEL = object()


def _continuation(_details):
    return _SENTINEL


def test_fails_closed_when_token_unset_and_not_optional():
    interceptor = server.AuthInterceptor(token="", auth_optional=False)
    handler = interceptor.intercept_service(_continuation, _FakeCallDetails())
    assert handler is interceptor._reject_unary_unary
    assert handler is not _SENTINEL


def test_opt_out_allows_all_when_token_unset():
    interceptor = server.AuthInterceptor(token="", auth_optional=True)
    handler = interceptor.intercept_service(_continuation, _FakeCallDetails())
    assert handler is _SENTINEL


def test_health_bypasses_auth_even_when_failing_closed():
    interceptor = server.AuthInterceptor(token="", auth_optional=False)
    details = _FakeCallDetails(method="/grpc.health.v1.Health/Check")
    assert interceptor.intercept_service(_continuation, details) is _SENTINEL


def test_valid_token_passes_and_invalid_rejects():
    interceptor = server.AuthInterceptor(token="s3cret", auth_optional=False)

    ok = _FakeCallDetails(invocation_metadata=[("authorization", "Bearer s3cret")])
    assert interceptor.intercept_service(_continuation, ok) is _SENTINEL

    bad = _FakeCallDetails(invocation_metadata=[("authorization", "Bearer wrong")])
    assert interceptor.intercept_service(_continuation, bad) is interceptor._reject_unary_unary

    missing = _FakeCallDetails()
    assert interceptor.intercept_service(_continuation, missing) is interceptor._reject_unary_unary


def test_serve_refuses_to_start_when_token_unset_and_not_optional(monkeypatch):
    monkeypatch.setattr(config, "ROUTE_SOLVER_AUTH_TOKEN", "")
    monkeypatch.setattr(config, "AUTH_OPTIONAL", False)
    with pytest.raises(SystemExit) as exc:
        server.serve()
    assert exc.value.code == 1
