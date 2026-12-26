"""Application settings for the RAG-Based University Textbook Chatbot.

Every value can be changed with an environment variable or with a local
``.env`` file. No credential is stored in the source code.

Important settings:
    EMBEDDING_MODEL        Sentence Transformers model used for embeddings.
    CHUNK_SIZE / OVERLAP   Text chunking parameters.
    TOP_K                  Number of chunks retrieved for each question.
    MIN_RELEVANCE_SCORE    Cosine similarity gate for out-of-scope detection.
    LLM_PROVIDER           groq | openai | openrouter | ollama
    LLM_MODEL              Chat model name for the selected provider.
    GROQ_API_KEY           API key for Groq (the default provider).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

# Load the local .env file once. Real environment variables win over the file.
load_dotenv(ENV_FILE, override=False)

# Supported LLM providers. Groq, OpenAI and OpenRouter use the OpenAI-compatible
# Chat Completions protocol. Ollama runs a model on the local machine.
LLM_PROVIDERS: dict[str, dict[str, str | None]] = {
    "groq": {
        "label": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "default_model": "openai/gpt-oss-20b",
        "signup_url": "https://console.groq.com/keys",
    },
    "openai": {
        "label": "OpenAI",
        "base_url": None,  # library default endpoint
        "api_key_env": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
        "signup_url": "https://platform.openai.com/api-keys",
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "default_model": "openai/gpt-4o-mini",
        "signup_url": "https://openrouter.ai/keys",
    },
    "ollama": {
        "label": "Ollama (local)",
        "base_url": "http://localhost:11434",
        "api_key_env": None,  # local server, no API key
        "default_model": "llama3.2",
        "signup_url": "https://ollama.com/download",
    },
}


def _env_text(name: str, default: str) -> str:
    """Return a stripped environment string, or ``default`` when it is empty."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def _env_int(name: str, default: int) -> int:
    """Return an integer environment value, or ``default`` when it is empty."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name} must be an integer. Got: {raw!r}."
        ) from exc


def _env_float(name: str, default: float) -> float:
    """Return a float environment value, or ``default`` when it is empty."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name} must be a number. Got: {raw!r}."
        ) from exc


def _env_bool(name: str, default: bool) -> bool:
    """Return a boolean environment value, or ``default`` when it is empty."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable container with all runtime settings."""

    # Interface
    app_title: str
    app_subtitle: str

    # Embeddings and retrieval
    embedding_model_name: str
    embedding_device: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_relevance_score: float
    expand_neighbors: bool
    neighbor_min_score: float

    # LLM
    llm_provider: str
    llm_model: str
    llm_temperature: float
    llm_max_tokens: int
    llm_request_timeout: int
    llm_history_turns: int
    llm_reasoning_effort: str
    llm_rate_limit_retries: int

    # Generation guards
    max_question_chars: int
    max_history_answer_chars: int

    @property
    def provider_info(self) -> dict[str, str | None] | None:
        """Return the preset for the configured provider, if it is known."""
        return LLM_PROVIDERS.get(self.llm_provider)

    @property
    def llm_api_key(self) -> str:
        """Return the API key for the selected provider (empty for Ollama)."""
        info = self.provider_info
        if not info or not info["api_key_env"]:
            return ""
        return os.getenv(str(info["api_key_env"]), "").strip()

    @property
    def llm_base_url(self) -> str | None:
        """Return the API endpoint for the selected provider."""
        info = self.provider_info
        if not info:
            return None
        if self.llm_provider == "ollama":
            return _env_text("OLLAMA_BASE_URL", str(info["base_url"]))
        preset = info["base_url"] or ""
        return _env_text("LLM_BASE_URL", _env_text("OPENAI_BASE_URL", preset)) or None

    @property
    def llm_api_key_env(self) -> str | None:
        """Return the name of the environment variable that holds the key."""
        info = self.provider_info
        return str(info["api_key_env"]) if info and info["api_key_env"] else None

    @property
    def llm_signup_url(self) -> str | None:
        """Return the page where a user can create an API key."""
        info = self.provider_info
        return str(info["signup_url"]) if info and info["signup_url"] else None

    @property
    def llm_configured(self) -> bool:
        """Tell whether answer generation can be attempted with this config."""
        if self.provider_info is None:
            return False
        if self.llm_provider == "ollama":
            return True
        return bool(self.llm_api_key)

    @property
    def llm_display_name(self) -> str:
        """Return a short label such as 'Groq / openai/gpt-oss-20b'."""
        info = self.provider_info
        label = str(info["label"]) if info else self.llm_provider
        return f"{label} / {self.llm_model}"


def _build_settings() -> Settings:
    """Read the environment and build the settings object."""
    provider = _env_text("LLM_PROVIDER", "groq").lower()
    provider_info = LLM_PROVIDERS.get(provider)
    default_model = (
        str(provider_info["default_model"]) if provider_info else "openai/gpt-oss-20b"
    )

    chunk_size = _env_int("CHUNK_SIZE", 1000)
    chunk_overlap = _env_int("CHUNK_OVERLAP", 200)
    if chunk_size < 100:
        raise ValueError("CHUNK_SIZE must be at least 100 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")

    top_k = _env_int("TOP_K", 4)
    if top_k < 1:
        raise ValueError("TOP_K must be at least 1.")

    reasoning_effort = _env_text("LLM_REASONING_EFFORT", "low").lower()
    if reasoning_effort not in {"", "low", "medium", "high"}:
        raise ValueError("LLM_REASONING_EFFORT must be one of: low, medium, high, or empty.")

    return Settings(
        app_title="University Textbook Assistant",
        app_subtitle="AI-Powered Learning Through Your Course Materials",
        embedding_model_name=_env_text(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        embedding_device=_env_text("EMBEDDING_DEVICE", "cpu"),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        min_relevance_score=_env_float("MIN_RELEVANCE_SCORE", 0.30),
        expand_neighbors=_env_bool("EXPAND_NEIGHBORS", True),
        neighbor_min_score=_env_float("NEIGHBOR_MIN_SCORE", 0.30),
        llm_provider=provider,
        llm_model=_env_text("LLM_MODEL", default_model),
        llm_temperature=_env_float("LLM_TEMPERATURE", 0.1),
        llm_max_tokens=_env_int("LLM_MAX_TOKENS", 900),
        llm_request_timeout=_env_int("LLM_REQUEST_TIMEOUT", 60),
        llm_history_turns=_env_int("LLM_HISTORY_TURNS", 2),
        llm_reasoning_effort=reasoning_effort,
        llm_rate_limit_retries=max(0, _env_int("LLM_RATE_LIMIT_RETRIES", 3)),
        max_question_chars=600,
        max_history_answer_chars=450,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings."""
    return _build_settings()
