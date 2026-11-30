"""Verify Gemini API connectivity with a single minimal request.

Usage::

    python -m app.llm.verify

Makes one real ``generateContent`` call to the configured model using
``httpx`` against the official Gemini REST API.  Reports success or a
sanitised failure (missing key, invalid key, model access, quota, timeout).
Exits with code 0 on success, 1 on failure.  Never prints the API key.
"""

from __future__ import annotations

import sys

import httpx

from app.core.settings import get_settings

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
TIMEOUT_SECONDS = 30


def verify() -> None:
    settings = get_settings()

    # Treat missing or whitespace-only key as unconfigured
    if not settings.GEMINI_API_KEY or not settings.GEMINI_API_KEY.get_secret_value().strip():
        print("FAIL: GEMINI_API_KEY is not configured or empty.")
        sys.exit(1)

    model = settings.GEMINI_MODEL
    api_key = settings.GEMINI_API_KEY.get_secret_value().strip()

    url = f"{GEMINI_API_BASE}/models/{model}:generateContent"

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": "Respond with exactly: hello"}
                ]
            }
        ],
    }

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    print(f"Verifying Gemini model: {model}")
    print(f"Endpoint: {url}")

    try:
        response = httpx.post(
            url, json=payload, headers=headers, timeout=TIMEOUT_SECONDS
        )
    except httpx.TimeoutException:
        print(f"FAIL: Request timed out after {TIMEOUT_SECONDS}s.")
        sys.exit(1)
    except httpx.RequestError as exc:
        print(f"FAIL: Network error – {type(exc).__name__}: {exc}")
        sys.exit(1)

    if response.status_code == 200:
        try:
            data = response.json()
            candidates = data.get("candidates")
            if not candidates or not isinstance(candidates, list):
                print("FAIL: HTTP 200 returned but response payload structure is invalid.")
                sys.exit(1)

            text_out = (
                candidates[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            if not text_out or not text_out.strip():
                print("FAIL: Model responded but returned empty text.")
                sys.exit(1)

            print(f"OK: Model responded – {text_out.strip()!r}")
            print()
            print(
                "NOTE: One successful request does not verify your free-tier quota."
            )
            print(
                "Please check the model's active quota in Google AI Studio:"
            )
            print("  https://aistudio.google.com/apikey")
            sys.exit(0)
        except Exception as parse_err:
            print(f"FAIL: HTTP 200 returned but JSON parsing failed: {type(parse_err).__name__}")
            sys.exit(1)

    # --- Categorise failures sanitizing error detail ---
    try:
        error_body = response.json()
        error_info = error_body.get("error", {})
        error_msg = error_info.get("message", "")
        error_status = error_info.get("status", "")
    except Exception:
        error_msg = response.text[:200]
        error_status = ""

    if response.status_code == 400:
        if "API_KEY_INVALID" in error_msg or error_status == "INVALID_ARGUMENT":
            print(f"FAIL: Invalid API key ({error_status}) – {error_msg}")
        else:
            print(f"FAIL: Bad request – {error_msg}")
    elif response.status_code == 403:
        if "API_KEY_INVALID" in error_msg or "PERMISSION_DENIED" in error_status:
            print(f"FAIL: Permission denied / Invalid API key – {error_msg}")
        else:
            print(f"FAIL: Permission denied – {error_msg}")
    elif response.status_code == 404:
        print(f"FAIL: Model not found – {model}")
        print(f"  Detail: {error_msg}")
        print("  The model name may be incorrect or not available on your plan.")
    elif response.status_code == 429:
        print(f"FAIL: Quota exceeded or rate limited – {error_msg}")
    else:
        print(
            f"FAIL: HTTP {response.status_code} ({error_status}) – {error_msg}"
        )

    sys.exit(1)


if __name__ == "__main__":
    verify()
