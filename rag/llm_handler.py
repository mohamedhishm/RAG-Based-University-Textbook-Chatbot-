"""Modular Large Language Model integration.

The default provider is Groq, which offers an OpenAI-compatible Chat
Completions API and a free tier. OpenAI, OpenRouter, and a local Ollama server
are supported through the same interface. The provider, model, and credentials
are read from the environment (``.env``), never from the source code.

If no API key is configured, :class:`LLMNotConfiguredError` is raised with a
clear setup message, so the application can show instructions instead of
crashing.
"""

from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import LLM_PROVIDERS, Settings


class LLMError(Exception):
    """Raised when the language model request fails."""


class LLMNotConfiguredError(LLMError):
    """Raised when the selected provider has no usable configuration."""


# Keys that could appear in error messages are masked before they are shown.
_KEY_PATTERN = re.compile(r"(gsk_[A-Za-z0-9]+|sk-[A-Za-z0-9_\-]{8,}|sk-or-[A-Za-z0-9_\-]+)")
_RETRY_AFTER_PATTERN = re.compile(r"try again in ([\d.]+)\s*s", re.IGNORECASE)


def _mask_secrets(text: str) -> str:
    return _KEY_PATTERN.sub("[hidden]", text)


def _rate_limit_wait(message: str) -> float | None:
    """Return the number of seconds to wait when the provider rate-limited us."""
    lowered = message.lower()
    if "429" not in message and "rate limit" not in lowered and "rate_limit" not in lowered:
        return None
    match = _RETRY_AFTER_PATTERN.search(message)
    wait = float(match.group(1)) + 0.5 if match else 3.0
    return min(wait, 30.0)


def _content_to_text(content: Any) -> str:
    """Convert a LangChain message content value to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in {"text", "output_text"}:
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return str(content)


class LLMHandler:
    """Create chat-model clients and generate grounded answers."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any = None

    @property
    def provider(self) -> str:
        return self._settings.llm_provider

    @property
    def model(self) -> str:
        return self._settings.llm_model

    @property
    def display_name(self) -> str:
        return self._settings.llm_display_name

    def is_configured(self) -> bool:
        """True when the provider can be called with the current settings."""
        return self._settings.llm_configured

    def setup_message(self) -> str:
        """Return step-by-step instructions that fix a missing configuration."""
        settings = self._settings
        info = settings.provider_info
        if info is None:
            known = ", ".join(sorted(LLM_PROVIDERS))
            return (
                f"The language model provider '{settings.llm_provider}' is not supported. "
                f"Set LLM_PROVIDER in the .env file to one of: {known}. "
                "Then restart the application."
            )
        if settings.llm_provider == "ollama":
            return (
                "The local Ollama server is not reachable. Start Ollama, then run "
                f"'ollama pull {settings.llm_model}' in a terminal. Check that "
                f"OLLAMA_BASE_URL points to the server ({settings.llm_base_url})."
            )

        key_variable = settings.llm_api_key_env or "API_KEY"
        lines = [
            "Answer generation is not available because no API key is configured "
            "for the language model.",
            "To enable it:",
            f"1. Create an API key at {settings.llm_signup_url}.",
            "2. Open the .env file in the project folder. Copy .env.example to .env "
            "if the file does not exist yet.",
            f"3. Set {key_variable}=your_key_here and keep LLM_PROVIDER={settings.llm_provider}.",
            "4. Restart the application with: streamlit run app.py",
            "Document upload, indexing, retrieval, and references work without a key. "
            "Only answer generation needs it.",
        ]
        return "\n".join(lines)

    def _build_client(self) -> Any:
        """Create the LangChain chat client lazily on the first request."""
        settings = self._settings
        provider = settings.llm_provider

        if settings.provider_info is None:
            raise LLMNotConfiguredError(self.setup_message())

        try:
            if provider == "ollama":
                from langchain_ollama import ChatOllama

                return ChatOllama(
                    model=settings.llm_model,
                    base_url=settings.llm_base_url,
                    temperature=settings.llm_temperature,
                    num_predict=settings.llm_max_tokens,
                )

            if not settings.llm_api_key:
                raise LLMNotConfiguredError(self.setup_message())

            from langchain_openai import ChatOpenAI

            client_options: dict[str, Any] = {
                "model": settings.llm_model,
                "api_key": settings.llm_api_key,
                "base_url": settings.llm_base_url,
                "temperature": settings.llm_temperature,
                "max_tokens": settings.llm_max_tokens,
                "timeout": settings.llm_request_timeout,
                "max_retries": 1,
            }
            # Groq's gpt-oss models are reasoning models. A low reasoning effort
            # keeps answers fast and reduces token use on the free tier.
            if (
                provider == "groq"
                and settings.llm_reasoning_effort
                and "gpt-oss" in settings.llm_model.lower()
            ):
                client_options["reasoning_effort"] = settings.llm_reasoning_effort
            return ChatOpenAI(**client_options)
        except LLMNotConfiguredError:
            raise
        except Exception as exc:
            raise LLMError(
                "The language model client could not be created. "
                f"Details: {_mask_secrets(str(exc))}"
            ) from exc

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Send one prompt pair to the chat model and return its answer.

        Raises:
            LLMNotConfiguredError: No API key or provider is configured.
            LLMError: The provider returned an error or an empty answer.
        """
        settings = self._settings
        if not settings.llm_configured:
            raise LLMNotConfiguredError(self.setup_message())

        if self._client is None:
            self._client = self._build_client()

        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        attempts = max(1, settings.llm_rate_limit_retries + 1)
        response: Any = None
        for attempt in range(attempts):
            try:
                response = self._client.invoke(messages)
                break
            except Exception as exc:
                error_text = str(exc)
                wait = _rate_limit_wait(error_text)
                if wait is not None and attempt < attempts - 1:
                    # Free-tier rate limit: wait as suggested, then try again.
                    time.sleep(wait)
                    continue
                if wait is not None:
                    raise LLMError(
                        "The language model provider rate-limited the request (the free-tier "
                        "limit was reached). Wait about a minute and ask again, or choose a "
                        "smaller LLM_MODEL in the .env file."
                    ) from exc
                raise LLMError(
                    "The language model request failed. Check your internet connection, "
                    "the API key, and the model name in the .env file. "
                    f"Details: {_mask_secrets(error_text)[:300]}"
                ) from exc

        if response is None:
            raise LLMError("The language model did not return a response. Please try again.")

        answer = _content_to_text(getattr(response, "content", "")).strip()
        if not answer:
            raise LLMError("The language model returned an empty answer. Please try again.")
        return answer
