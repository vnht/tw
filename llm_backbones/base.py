from abc import ABC, abstractmethod


class LLMBackbone(ABC):
    """Abstract base for all LLM backends used by EquiWorld."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's text completion given system + user prompts."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for this backbone."""
