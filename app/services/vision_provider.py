from __future__ import annotations

import asyncio
import base64
import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import Settings


class VisionProviderError(RuntimeError):
    retriable = False
    category = "provider_error"


class ProviderAuthenticationError(VisionProviderError):
    category = "authentication"


class ProviderPermissionError(VisionProviderError):
    category = "permission"


class ProviderRateLimitError(VisionProviderError):
    retriable = True
    category = "rate_limit"


class ProviderTimeoutError(VisionProviderError):
    retriable = True
    category = "timeout"


class ProviderConnectionError(VisionProviderError):
    retriable = True
    category = "connection"


class ProviderModelNotFoundError(VisionProviderError):
    category = "model_not_found"


class ProviderUnsupportedModalityError(VisionProviderError):
    category = "unsupported_modality"


class ProviderInvalidResponseError(VisionProviderError):
    category = "invalid_response"


class ProviderServerError(VisionProviderError):
    retriable = True
    category = "server_error"


class VisionProviderTimeout(ProviderTimeoutError):
    pass


class VisionProviderRateLimit(ProviderRateLimitError):
    pass


class VisionProviderHTTPError(VisionProviderError):
    def __init__(self, status_code: int, body: str, *, category: str = "http_error", retriable: bool = False):
        self.status_code = status_code
        self.body = _sanitize_error_body(body)
        self.category = category
        self.retriable = retriable
        super().__init__(f"Vision provider request failed with HTTP {status_code}: {self.body}")


@dataclass(frozen=True)
class VisionImage:
    role: str
    mime_type: str
    data: bytes
    filename: str

    @property
    def byte_size(self) -> int:
        return len(self.data)


@dataclass(frozen=True)
class ProviderSemanticResponse:
    content: str
    raw_response: dict[str, Any]
    attempts: int
    duration_seconds: float
    provider: str | None = None
    model: str | None = None
    finish_reason: str | None = None
    fallback_used: bool = False
    primary_failure_category: str | None = None


class VisionSemanticProvider(Protocol):
    provider_name: str
    model: str

    async def analyze(
        self,
        images: list[VisionImage],
        geometric_context: dict,
        prompt: str,
        response_schema: dict,
    ) -> ProviderSemanticResponse:
        ...


class BaseHTTPVisionProvider:
    provider_name: str
    auth_header_name = "Authorization"

    def __init__(self, *, model: str, base_url: str, api_key: str | None, timeout_seconds: int, max_retries: int):
        if not api_key:
            raise ProviderAuthenticationError(f"{self.provider_name} API key is required for semantic analysis.")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    async def analyze(
        self,
        images: list[VisionImage],
        geometric_context: dict,
        prompt: str,
        response_schema: dict,
    ) -> ProviderSemanticResponse:
        start = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 2):
            try:
                raw = await asyncio.to_thread(self._call, images, geometric_context, prompt, response_schema)
                content = self._extract_content(raw)
                finish_reason = self._finish_reason(raw)
                return ProviderSemanticResponse(
                    content=content,
                    raw_response=self._redact_raw_response(raw),
                    attempts=attempt,
                    duration_seconds=round(time.perf_counter() - start, 4),
                    provider=self.provider_name,
                    model=self.model,
                    finish_reason=finish_reason,
                )
            except urllib.error.HTTPError as exc:
                error = self._provider_http_error(exc)
                last_error = error
                normalized = self._normalize_http_error(error)
                if normalized.retriable and attempt <= self.max_retries:
                    await asyncio.sleep(_backoff(attempt))
                    continue
                raise normalized from exc
            except TimeoutError as exc:
                last_error = exc
                if attempt <= self.max_retries:
                    await asyncio.sleep(_backoff(attempt))
                    continue
                raise VisionProviderTimeout("Vision provider request timed out.") from exc
            except urllib.error.URLError as exc:
                last_error = exc
                if attempt <= self.max_retries:
                    await asyncio.sleep(_backoff(attempt))
                    continue
                raise ProviderConnectionError("Vision provider connection failed.") from exc
        raise VisionProviderError("Vision provider request failed.") from last_error

    def _call(self, images: list[VisionImage], geometric_context: dict, prompt: str, response_schema: dict) -> dict:
        raise NotImplementedError

    def _post(self, url: str, payload: dict, headers: dict[str, str]) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _extract_content(raw: dict) -> str:
        try:
            return raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderInvalidResponseError("Provider response did not contain message content.") from exc

    @staticmethod
    def _finish_reason(raw: dict) -> str | None:
        try:
            return raw["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            return None

    @staticmethod
    def _redact_raw_response(raw: dict) -> dict:
        return raw

    @staticmethod
    def _provider_http_error(exc: urllib.error.HTTPError) -> VisionProviderHTTPError:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            body = exc.reason if isinstance(exc.reason, str) else "No provider response body."
        return VisionProviderHTTPError(exc.code, body[:1000] or "No provider response body.")

    @staticmethod
    def _normalize_http_error(error: VisionProviderHTTPError) -> VisionProviderError:
        status = error.status_code
        if status == 401:
            return ProviderAuthenticationError("Vision provider authentication failed.")
        if status == 403:
            return ProviderPermissionError("Vision provider permission denied.")
        if status == 404:
            return ProviderModelNotFoundError("Configured vision model was not found.")
        if status == 408:
            return VisionProviderTimeout("Vision provider request timed out.")
        if status == 429:
            return VisionProviderRateLimit("Vision provider rate limit exceeded.")
        if status in {400, 415, 422} and _looks_like_modality_error(error.body):
            return ProviderUnsupportedModalityError("Configured vision model or endpoint does not support the requested image input.")
        if 500 <= status < 600:
            return ProviderServerError("Vision provider service failed temporarily.")
        return error


class KrutrimVisionProvider(BaseHTTPVisionProvider):
    provider_name = "krutrim"

    def __init__(self, settings: Settings):
        super().__init__(
            model=settings.krutrim_vision_model,
            base_url=settings.krutrim_base_url,
            api_key=settings.krutrim_api_key,
            timeout_seconds=settings.krutrim_timeout_seconds,
            max_retries=settings.krutrim_max_retries,
        )
        self.temperature = settings.krutrim_temperature
        self.max_output_tokens = settings.krutrim_max_output_tokens

    def _call(self, images: list[VisionImage], geometric_context: dict, prompt: str, response_schema: dict) -> dict:
        payload = self._payload(images, geometric_context, prompt, response_schema)
        return self._post(
            f"{self.base_url}/chat/completions",
            payload,
            {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )

    def _payload(self, images: list[VisionImage], geometric_context: dict, prompt: str, response_schema: dict) -> dict:
        prompt_text = _combined_text_context(prompt, geometric_context)
        content = _message_content(prompt_text, images)
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Return only valid JSON matching the requested semantic scene schema."},
                {"role": "user", "content": content},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }


class SarvamGemmaProvider(BaseHTTPVisionProvider):
    provider_name = "sarvam"

    def __init__(self, settings: Settings):
        super().__init__(
            model=settings.sarvam_vision_model,
            base_url=settings.sarvam_base_url,
            api_key=settings.sarvam_api_key,
            timeout_seconds=settings.sarvam_timeout_seconds,
            max_retries=settings.sarvam_max_retries,
        )
        self.temperature = settings.vision_temperature
        self.max_output_tokens = settings.vision_max_output_tokens
        self.seed = settings.vision_seed

    def _call(self, images: list[VisionImage], geometric_context: dict, prompt: str, response_schema: dict) -> dict:
        prompt_text = _combined_text_context(prompt, geometric_context)
        content = _message_content(prompt_text, images)
        payload = self._base_payload(content)
        format_variants = [
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "semantic_scene",
                        "schema": response_schema,
                        "strict": True,
                        "description": "Validated semantic kitchen scene output.",
                    },
                },
            },
            {"response_format": {"type": "json_object"}},
            {},
        ]
        last_error: urllib.error.HTTPError | None = None
        for index, format_payload in enumerate(format_variants):
            try:
                return self._post(
                    self.base_url,
                    payload | format_payload,
                    {
                        "Content-Type": "application/json",
                        "api-subscription-key": self.api_key,
                    },
                )
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in {400, 422} and index < len(format_variants) - 1:
                    continue
                raise
        if last_error:
            raise last_error
        raise VisionProviderError("Vision provider request failed before sending a request.")

    def _base_payload(self, content: str | list[dict]) -> dict:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a careful kitchen drawing semantic analysis model."},
                {"role": "user", "content": content},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "seed": self.seed,
        }


class FallbackVisionProvider:
    provider_name = "fallback"

    def __init__(self, primary: VisionSemanticProvider, fallback: VisionSemanticProvider | None):
        self.primary = primary
        self.fallback = fallback
        self.model = primary.model

    async def analyze(
        self,
        images: list[VisionImage],
        geometric_context: dict,
        prompt: str,
        response_schema: dict,
    ) -> ProviderSemanticResponse:
        try:
            return await self.primary.analyze(images, geometric_context, prompt, response_schema)
        except VisionProviderError as exc:
            if not self.fallback or not getattr(exc, "retriable", False):
                raise
            response = await self.fallback.analyze(images, geometric_context, prompt, response_schema)
            return ProviderSemanticResponse(
                content=response.content,
                raw_response=response.raw_response,
                attempts=response.attempts,
                duration_seconds=response.duration_seconds,
                provider=response.provider,
                model=response.model,
                finish_reason=response.finish_reason,
                fallback_used=True,
                primary_failure_category=getattr(exc, "category", exc.__class__.__name__),
            )


def _combined_text_context(prompt: str, geometric_context: dict) -> str:
    return (
        prompt
        + "\n\nIMAGE 1: normalized kitchen drawing; primary semantic evidence."
        + "\nIMAGE 2: annotated structural reference; region IDs and boxes."
        + "\nGEOMETRIC CONTEXT: compact normalized coordinates from gemma_input.json."
        + "\nReturn JSON only. Do not include Markdown fences or explanatory prose."
        + "\n\nGeometric context JSON:\n"
        + json.dumps(geometric_context, separators=(",", ":"))
    )


def _message_content(prompt_text: str, images: list[VisionImage]) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": prompt_text}]
    labels = {
        "primary": "IMAGE 1 normalized kitchen drawing",
        "structural_reference": "IMAGE 2 annotated structural reference",
    }
    for image in images:
        encoded = base64.b64encode(image.data).decode("ascii")
        content.append({"type": "text", "text": labels.get(image.role, image.filename)})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{image.mime_type};base64,{encoded}",
                },
            }
        )
    return content


def _sanitize_error_body(body: str) -> str:
    compact = " ".join(body.split())
    if "base64," in compact:
        compact = compact.split("base64,", 1)[0] + "base64,[redacted]"
    return compact[:1000] or "No provider response body."


def _looks_like_modality_error(body: str) -> bool:
    lowered = body.lower()
    return any(token in lowered for token in ["image", "modality", "multimodal", "unsupported", "image_url"])


def _backoff(attempt: int) -> float:
    return min(8.0, (2 ** (attempt - 1)) + random.uniform(0, 0.25))


def _build_provider(name: str, settings: Settings) -> VisionSemanticProvider:
    if name == "krutrim":
        return KrutrimVisionProvider(settings)
    if name == "sarvam":
        return SarvamGemmaProvider(settings)
    raise VisionProviderError(f"Unsupported vision provider: {name}")


def get_vision_provider(settings: Settings) -> VisionSemanticProvider:
    primary = _build_provider(settings.vision_primary_provider, settings)
    fallback = None
    if settings.vision_fallback_enabled and settings.vision_fallback_provider:
        fallback = _build_provider(settings.vision_fallback_provider, settings)
    return FallbackVisionProvider(primary, fallback) if fallback else primary
