"""Google Gemini API service module for RESQ-AI.

Separated from UI and agent logic so live Gemini multimodal reasoning can be
enabled via GEMINI_API_KEY and RESQ_MOCK_MODE=false without rewriting agents.
"""

from __future__ import annotations

from typing import Any

from config.settings import AppConfig, get_secret
from utils.logger import get_logger

logger = get_logger("resq_ai.services.gemini")


class GeminiService:
    """Wrapper around Google Gemini API with deterministic Mock Mode fallback."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._api_key = get_secret("GEMINI_API_KEY")
        self._auth_blocked_reason: str | None = None

    @property
    def is_live_ready(self) -> bool:
        """True only when Mock Mode is disabled, key is set, and key isn't blocked."""
        return (not self.config.mock_mode) and bool(self._api_key) and (self._auth_blocked_reason is None)

    def analyze_disaster_context(
        self,
        prompt: str,
        image_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Run multimodal or text reasoning via Gemini, or return structured mock status.

        Never invents live API responses when running in Mock Mode.
        """
        if not self.is_live_ready:
            return {
                "mode": "mock",
                "model": "deterministic-mock-reasoner",
                "live_api_called": False,
                "text": (
                    "[MOCK MODE] Gemini API not invoked. Deterministic local heuristics "
                    "were used for disaster assessment."
                ),
            }

        try:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=4000),
            )
            contents: list[Any] = [prompt]
            if image_bytes:
                contents.append(types.Part.from_bytes(data=image_bytes, mime_type="image/png"))

            response = client.models.generate_content(
                model=self.config.gemini_model,
                contents=contents,
            )
            return {
                "mode": "live",
                "model": self.config.gemini_model,
                "live_api_called": True,
                "text": response.text or "",
            }
        except Exception as exc:
            err_str = str(exc)
            if "403" in err_str or "401" in err_str or "PERMISSION_DENIED" in err_str:
                self._auth_blocked_reason = err_str
            logger.warning("Gemini API call failed; falling back to local mock reasoning: %s", exc)
            return {
                "mode": "mock_fallback",
                "model": self.config.gemini_model,
                "live_api_called": False,
                "error": str(exc),
                "text": f"[FALLBACK MOCK] Gemini API unavailable ({exc}). Using local heuristics.",
            }
