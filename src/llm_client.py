"""
LLM Client Factory Module

Builds the client for SubQ Savant 1.4, Subquadratic's long-context reasoning
model. The SubQ API is OpenAI-compatible, so the app talks to it through the
OpenAI SDK with the SubQ base URL and the same chat.completions interface the
rest of the code already uses.
"""

import logging

logger = logging.getLogger(__name__)

# Default configurations
DEFAULT_SUBQ_MODEL = "subq-savant-1.4"
DEFAULT_SUBQ_BASE_URL = "https://api.subq.ai/v1"


class LLMClientWrapper:
    """
    A wrapper that provides a unified interface for LLM clients.

    Exposes:
    - chat.completions.create(): The standard completion API
    - model: The configured model name for this client
    """

    def __init__(self, client, model: str):
        """
        Initialize the wrapper.

        Args:
            client: The underlying OpenAI-compatible client
            model: The model name to use for completions
        """
        self._client = client
        self._model = model

        # Expose the chat.completions interface directly
        self.chat = client.chat

    @property
    def model(self) -> str:
        """Return the configured model name for this client."""
        return self._model


def create_llm_client(config) -> LLMClientWrapper:
    """
    Create a SubQ Savant 1.4 client.

    The SubQ API is OpenAI-compatible (Chat Completions and Responses), so
    this uses the OpenAI SDK pointed at https://api.subq.ai/v1.

    Args:
        config: Config object with get() method for retrieving settings

    Returns:
        LLMClientWrapper: A wrapped client with unified interface

    Raises:
        ValueError: If SUBQ_API_KEY is not configured

    Environment Variables:
        SUBQ_API_KEY: API key for the SubQ API (required)
        SUBQ_MODEL: Model ID (default: "subq-savant-1.4")
        SUBQ_BASE_URL: API base URL (default: "https://api.subq.ai/v1")
    """
    import os
    from openai import OpenAI

    api_key = os.getenv("SUBQ_API_KEY") or config.get("subq_api_key")
    if not api_key:
        raise ValueError(
            "SUBQ_API_KEY not configured. "
            "Please set the SUBQ_API_KEY environment variable "
            "or run 'stock-tracker setup-ai' to configure it."
        )

    base_url = (
        os.getenv("SUBQ_BASE_URL")
        or config.get("subq_base_url")
        or DEFAULT_SUBQ_BASE_URL
    )
    model = (
        os.getenv("SUBQ_MODEL")
        or config.get("subq_model")
        or DEFAULT_SUBQ_MODEL
    )

    logger.info(f"Creating SubQ LLM client with model: {model}")

    client = OpenAI(api_key=api_key, base_url=base_url)
    return LLMClientWrapper(client, model)
