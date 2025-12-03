import os
import logging
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

logger = logging.getLogger(__name__)

try:
    # Newer OpenAI SDK interface
    from openai import OpenAI
except Exception as import_error:
    OpenAI = None  # type: ignore
    logger.error(f"Failed to import OpenAI SDK: {import_error}")


class OpenAIService:
    """
    Thin wrapper around OpenAI client that:
    - Reads OPENAI_API_KEY from env
    - Provides simple text completion helper
    - Adds defensive error handling and logging
    """

    def __init__(self) -> None:
        self._api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
        if not self._api_key:
            logger.warning("OPENAI_API_KEY is not set. OpenAI features will be disabled.")
        if OpenAI is None:
            self._client = None
        else:
            # OpenAI() picks up api key from env by default; pass explicitly for clarity
            self._client = OpenAI(api_key=self._api_key) if self._api_key else None

    def is_configured(self) -> bool:
        return self._client is not None

    def simple_chat(self, prompt: str, model: Optional[str] = None) -> str:
        """
        Minimal helper for a single-turn chat completion.
        Returns a best-effort string; raises no exceptions to the caller.
        """
        if not self._client:
            return "OpenAI not configured"

        selected_model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        try:
            response = self._client.chat.completions.create(
                model=selected_model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
            )
            content = response.choices[0].message.content if response.choices else ""
            return content or ""
        except Exception as e:
            logger.exception(f"OpenAI API error: {e}")
            return "OpenAI request failed"


