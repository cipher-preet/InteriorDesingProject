# Semantic Provider Migration

Krutrim Cloud is the primary semantic vision provider. Sarvam remains available only as a temporary configurable fallback.

Obtain the Krutrim model API key from:

Krutrim Cloud Console -> Key Management System -> Model API Keys -> Create API key

The OpenAI-compatible endpoint configured by default is:

```text
https://cloud.olakrutrim.com/v1
```

The model ID is configurable with `KRUTRIM_VISION_MODEL`. The checked-in default is `gemma-4-31b-it`, but deployment should use the exact model string copied from the current Krutrim Console, current documentation, or `GET /v1/models`.

Production target:

```env
VISION_PRIMARY_PROVIDER=krutrim
VISION_FALLBACK_ENABLED=false
```

Temporary fallback mode:

```env
VISION_PRIMARY_PROVIDER=krutrim
VISION_FALLBACK_PROVIDER=sarvam
VISION_FALLBACK_ENABLED=true
```

Rollback:

```env
VISION_PRIMARY_PROVIDER=sarvam
```

Live verification is opt-in and may be billable:

```powershell
$env:RUN_LIVE_KRUTRIM_TEST="true"
$env:KRUTRIM_API_KEY="<redacted>"
python scripts/verify_krutrim.py storage/processed/<analysis_id>
```

The expected request format is OpenAI-compatible chat completions with a text content item plus two `image_url` data URLs. The images are labelled in text as `IMAGE 1` for `normalized.jpg` and `IMAGE 2` for `annotated.jpg`. If Krutrim rejects data URLs for the configured model, update only `KrutrimVisionProvider` with the verified provider-specific format.
