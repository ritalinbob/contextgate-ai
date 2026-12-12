"""Model-agnostic OpenRouter gateway with tier routing, fallback, and cost metering."""

from dataclasses import dataclass
import time
import httpx

from contextgate.config import MODEL_PRICING_USD_PER_1M, Settings


class GatewayUnavailableError(Exception):
    """Raised when primary and fallback model calls both fail."""


@dataclass(frozen=True)
class GatewayResult:
    """Normalized LLM completion result with usage and cost metrics."""

    content: str
    model_used: str
    fallback_triggered: bool
    latency_ms: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_USD_PER_1M.get(model, (0.0, 0.0))
    cost = (input_tokens * in_price + output_tokens * out_price) / 1_000_000.0
    return round(cost, 8)


class ModelGateway:
    """Async OpenAI-compatible client routing requests via OpenRouter."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._transport = transport

    def _select_primary_model(self, route_tier: str, model_override: str | None) -> str:
        if model_override:
            return model_override
        if route_tier == "reasoning":
            return self._settings.reasoning_model
        return self._settings.fast_model

    async def _call_model(
        self,
        client: httpx.AsyncClient,
        model: str,
        messages: list[dict[str, str]],
        json_mode: bool,
    ) -> GatewayResult:
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "temperature": 0.1,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self._settings.openrouter_api_key}",
            "HTTP-Referer": self._settings.app_url,
            "X-Title": self._settings.app_title,
        }

        start = time.perf_counter()
        response = await client.post("/chat/completions", json=payload, headers=headers)
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        if response.status_code == 429 or response.status_code >= 500:
            raise httpx.HTTPStatusError(
                f"Upstream error {response.status_code}",
                request=response.request,
                response=response,
            )
        response.raise_for_status()

        data = response.json()
        choices = data.get("choices") or []
        first_choice = choices[0] if choices and isinstance(choices[0], dict) else None
        message = first_choice.get("message") if first_choice else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ValueError("Malformed OpenRouter response: missing choice content")

        raw_usage = data.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)
        return GatewayResult(
            content=content,
            model_used=model,
            fallback_triggered=False,
            latency_ms=elapsed_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=_estimate_cost(model, input_tokens, output_tokens),
        )

    async def generate(
        self,
        messages: list[dict[str, str]],
        route_tier: str = "fast",
        model_override: str | None = None,
        json_mode: bool = False,
    ) -> GatewayResult:
        """Execute completion against primary model with automatic fallback."""
        if not self._settings.openrouter_api_key:
            raise GatewayUnavailableError("OPENROUTER_API_KEY is not configured")

        primary = self._select_primary_model(route_tier, model_override)
        candidates = list(dict.fromkeys([primary, self._settings.fallback_model]))
        errors: list[str] = []
        total_start = time.perf_counter()

        async with httpx.AsyncClient(
            base_url=self._settings.openrouter_base_url,
            timeout=self._settings.llm_timeout_seconds,
            transport=self._transport,
        ) as client:
            for idx, model in enumerate(candidates):
                try:
                    result = await self._call_model(
                        client,
                        model,
                        messages,
                        json_mode=json_mode and idx == 0,
                    )
                    total_elapsed_ms = int((time.perf_counter() - total_start) * 1000)
                    return GatewayResult(
                        content=result.content,
                        model_used=result.model_used,
                        fallback_triggered=idx > 0,
                        latency_ms=max(total_elapsed_ms, result.latency_ms),
                        input_tokens=result.input_tokens,
                        output_tokens=result.output_tokens,
                        estimated_cost_usd=result.estimated_cost_usd,
                    )
                except (httpx.HTTPError, ValueError) as exc:
                    errors.append(f"{model}: {exc}")

        raise GatewayUnavailableError(f"All model candidates failed: {'; '.join(errors)}")
