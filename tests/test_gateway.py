import json
import time
import httpx
import pytest

from contextgate.config import Settings
from contextgate.gateway import GatewayUnavailableError, ModelGateway


def _make_settings() -> Settings:
    return Settings(
        openrouter_api_key="sk-or-v1-test",
        jwt_secret="super-secret-jwt-key-1234567890-abcdef",
        fast_model="google/gemini-2.5-flash",
        reasoning_model="anthropic/claude-sonnet-4",
        fallback_model="openrouter/free",
    )


async def test_gateway_routes_fast_and_reasoning_tiers_and_computes_cost():
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen_models.append(body["model"])
        assert request.headers["authorization"] == "Bearer sk-or-v1-test"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Grounded answer [pub-faq-01]"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )

    gw = ModelGateway(_make_settings(), transport=httpx.MockTransport(handler))
    res_fast = await gw.generate([{"role": "user", "content": "Hi"}], route_tier="fast")
    res_reason = await gw.generate([{"role": "user", "content": "Why?"}], route_tier="reasoning")

    assert seen_models == ["google/gemini-2.5-flash", "anthropic/claude-sonnet-4"]
    assert res_fast.model_used == "google/gemini-2.5-flash"
    assert res_fast.fallback_triggered is False
    assert res_fast.latency_ms >= 0
    assert res_fast.estimated_cost_usd > 0.0
    assert res_reason.estimated_cost_usd > res_fast.estimated_cost_usd


async def test_gateway_falls_back_on_429_and_timeout():
    calls: list[str] = []

    def handler_429(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content.decode())["model"]
        calls.append(model)
        if model == "google/gemini-2.5-flash":
            return httpx.Response(429, json={"error": "rate_limited"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Recovered via fallback"}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 50},
            },
        )

    gw = ModelGateway(_make_settings(), transport=httpx.MockTransport(handler_429))
    res = await gw.generate([{"role": "user", "content": "Hello"}], route_tier="fast")
    assert calls == ["google/gemini-2.5-flash", "openrouter/free"]
    assert res.fallback_triggered is True
    assert res.model_used == "openrouter/free"
    assert res.content == "Recovered via fallback"

    def handler_timeout(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content.decode())["model"]
        if model == "google/gemini-2.5-flash":
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Recovered after timeout"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    gw_timeout = ModelGateway(_make_settings(), transport=httpx.MockTransport(handler_timeout))
    res_to = await gw_timeout.generate([{"role": "user", "content": "Hello"}], route_tier="fast")
    assert res_to.fallback_triggered is True
    assert res_to.content == "Recovered after timeout"


async def test_gateway_raises_unavailable_when_primary_and_fallback_fail():
    def handler_fail(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "upstream down"})

    gw = ModelGateway(_make_settings(), transport=httpx.MockTransport(handler_fail))
    with pytest.raises(GatewayUnavailableError):
        await gw.generate([{"role": "user", "content": "Hello"}], route_tier="fast")


async def test_gateway_handles_null_usage_and_null_message_and_drops_json_mode_on_fallback():
    seen_payloads: list[dict] = []

    def handler_null_and_fallback(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen_payloads.append(body)
        if body["model"] == "anthropic/claude-sonnet-4":
            return httpx.Response(
                200,
                json={"choices": [{"message": None}]},
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": None, "completion_tokens": None},
            },
        )

    gw = ModelGateway(_make_settings(), transport=httpx.MockTransport(handler_null_and_fallback))
    res = await gw.generate(
        [{"role": "user", "content": "Triage"}],
        route_tier="reasoning",
        json_mode=True,
    )
    assert res.fallback_triggered is True
    assert res.input_tokens == 0
    assert res.output_tokens == 0
    assert "response_format" in seen_payloads[0]
    assert "response_format" not in seen_payloads[1]


async def test_gateway_fallback_latency_includes_primary_attempt():
    def slow_fail_then_ok(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content.decode())["model"]
        if model == "google/gemini-2.5-flash":
            time.sleep(0.03)
            return httpx.Response(503, json={"error": "slow fail"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    gw = ModelGateway(_make_settings(), transport=httpx.MockTransport(slow_fail_then_ok))
    res = await gw.generate([{"role": "user", "content": "Hi"}], route_tier="fast")
    assert res.fallback_triggered is True
    assert res.latency_ms >= 25
