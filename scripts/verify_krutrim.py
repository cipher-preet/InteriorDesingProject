from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from app.config import Settings
from app.schemas.semantic import semantic_response_schema
from app.services.semantic_prompt import build_semantic_prompt
from app.services.vision_provider import KrutrimVisionProvider, VisionImage


def _list_models(settings: Settings) -> list[str]:
    request = urllib.request.Request(
        settings.krutrim_base_url.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {settings.krutrim_api_key}", "Content-Type": "application/json"},
        method="GET",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=settings.krutrim_timeout_seconds) as response:
        body = json.loads(response.read().decode("utf-8"))
    model_ids = [item.get("id", "") for item in body.get("data", []) if isinstance(item, dict)]
    print(f"models_status=success")
    print(f"models_latency_seconds={round(time.perf_counter() - started, 4)}")
    return model_ids


def _load_assets(analysis_dir: Path) -> tuple[list[VisionImage], dict]:
    normalized = analysis_dir / "normalized.jpg"
    annotated = analysis_dir / "annotated.jpg"
    gemma_input = analysis_dir / "gemma_input.json"
    context = json.loads(gemma_input.read_text(encoding="utf-8"))
    return (
        [
            VisionImage(role="primary", mime_type="image/jpeg", data=normalized.read_bytes(), filename=normalized.name),
            VisionImage(role="structural_reference", mime_type="image/jpeg", data=annotated.read_bytes(), filename=annotated.name),
        ],
        context,
    )


async def main() -> int:
    if os.getenv("RUN_LIVE_KRUTRIM_TEST") != "true":
        print("Set RUN_LIVE_KRUTRIM_TEST=true to make a real Krutrim request.")
        return 2
    if len(sys.argv) != 2:
        print("Usage: python scripts/verify_krutrim.py storage/processed/<analysis_id>")
        return 2

    settings = Settings()
    models = _list_models(settings)
    print(f"configured_model={settings.krutrim_vision_model}")
    model_listed = settings.krutrim_vision_model in models
    print(f"configured_model_listed={model_listed}")
    if not model_listed:
        print("Configured model was not returned by GET /v1/models; stopping before the billable multimodal request.")
        return 3
    provider = KrutrimVisionProvider(settings)
    images, context = _load_assets(Path(sys.argv[1]))
    schema = semantic_response_schema()
    prompt = build_semantic_prompt(prompt_version=settings.semantic_prompt_version, response_schema=schema)
    response = await provider.analyze(images, context, prompt, schema)

    print(f"provider={response.provider}")
    print(f"model={response.model}")
    print(f"status=success")
    print(f"latency_seconds={response.duration_seconds}")
    print(f"attempts={response.attempts}")
    print(f"finish_reason={response.finish_reason}")
    print(f"response_bytes={len(response.content.encode('utf-8'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
