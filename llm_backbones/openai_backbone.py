import logging
import os
import time

from openai import OpenAI

from .base import LLMBackbone

logger = logging.getLogger(__name__)

MAX_RETRIES = 3


class OpenAIBackbone(LLMBackbone):
    """GPT backbone via the OpenAI API."""

    def __init__(self, model: str = "gpt-5.2", temperature: float = 0.0):
        self.model = model
        self.temperature = temperature
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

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
                    max_completion_tokens=256,
                )
                return response.choices[0].message.content.strip()
            except Exception as exc:
                logger.warning(
                    "OpenAI request failed (attempt %d/%d): %s",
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
        return f"OpenAI/{self.model}"
