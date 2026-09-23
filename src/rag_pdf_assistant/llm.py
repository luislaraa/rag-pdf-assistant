"""Pluggable LLM providers.

Every provider implements the tiny ``LLM`` protocol (``generate(prompt) -> str``), so the
RAG pipeline does not care which vendor answers. SDKs are imported lazily: you only need
the package for the provider you actually use. API keys are read from the environment only.
"""

from __future__ import annotations

import os
from typing import Any, Protocol, runtime_checkable


class MissingCredentialsError(RuntimeError):
    """Raised when the selected provider has no credentials in the environment."""


@runtime_checkable
class LLM(Protocol):
    model: str

    def generate(self, prompt: str) -> str: ...


class GeminiLLM:
    """Google Gemini via the ``google-genai`` SDK (default provider, as in the original)."""

    default_model = "gemini-2.5-flash"

    def __init__(self, model: str | None = None, client: Any | None = None) -> None:
        self.model = model or self.default_model
        if client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise MissingCredentialsError("GEMINI_API_KEY is not set.")
            from google import genai

            client = genai.Client(api_key=api_key)
        self._client = client

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(model=self.model, contents=prompt)
        return (response.text or "").strip()


class AnthropicLLM:
    """Claude via the Anthropic API (``pip install '.[anthropic]'``)."""

    default_model = "claude-sonnet-5"

    def __init__(
        self, model: str | None = None, client: Any | None = None, max_tokens: int = 16000
    ) -> None:
        self.model = model or self.default_model
        self.max_tokens = max_tokens
        self._client = client if client is not None else self._make_client()

    def _make_client(self) -> Any:
        if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
            raise MissingCredentialsError("ANTHROPIC_API_KEY is not set.")
        import anthropic

        return anthropic.Anthropic()

    def generate(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            return "The model declined to answer this request."
        text = "".join(block.text for block in response.content if block.type == "text")
        return text.strip()


class BedrockLLM(AnthropicLLM):
    """Claude on Amazon Bedrock. Uses the standard AWS credential chain and ``AWS_REGION``."""

    default_model = "eu.anthropic.claude-sonnet-5"

    def _make_client(self) -> Any:
        region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
        if not region:
            raise MissingCredentialsError("AWS_REGION is not set.")
        from anthropic import AnthropicBedrockMantle

        return AnthropicBedrockMantle(aws_region=region)


PROVIDERS: dict[str, type[GeminiLLM] | type[AnthropicLLM]] = {
    "gemini": GeminiLLM,
    "anthropic": AnthropicLLM,
    "bedrock": BedrockLLM,
}


def get_llm(provider: str, model: str | None = None) -> LLM:
    try:
        cls = PROVIDERS[provider.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown LLM provider {provider!r}. Choose one of: {', '.join(PROVIDERS)}"
        ) from None
    return cls(model=model)
