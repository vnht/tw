import logging
import os
import time

from together import Together

from .base import LLMBackbone

logger = logging.getLogger(__name__)

MAX_RETRIES = 3


class TogetherBackbone(LLMBackbone):
    """Open-source model backbone via the Together AI API."""

    def __init__(self, model: str, temperature: float = 0.0):
        self.model = model
        self.temperature = temperature
        self.client = Together(api_key=os.getenv("TOGETHER_API_KEY"))

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=256,
                )
                return response.choices[0].message.content.strip()
            except Exception as exc:
                logger.warning(
                    "Together request failed (attempt %d/%d): %s",
                    attempt + 1,
                    MAX_RETRIES,
                    exc,
                )
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2**attempt)
                else:
                    raise

    @property
    def name(self) -> str:
        return f"Together/{self.model.split('/')[-1]}"
