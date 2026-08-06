"""Large Language Model integration layer.

Wraps multiple LLM providers (OpenAI, Anthropic, local models)
behind a unified ``LLMPort`` interface.
"""

from .base import BaseLLMClient, LLMResponse
from .deepseek import DeepSeekClient

__all__ = ["BaseLLMClient", "DeepSeekClient", "LLMResponse"]
