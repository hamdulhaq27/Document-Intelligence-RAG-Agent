"""Creates the connection to the language model on Groq."""

from langchain_groq import ChatGroq
from pydantic import SecretStr


class MissingApiKeyError(Exception):
    """No Groq API key was provided."""


def make_llm(
    api_key: str,
    model: str,
    reasoning_effort: str,
    timeout_seconds: float,
    max_retries: int,
    max_tokens: int,
) -> ChatGroq:
    """Build the chat client. No network call happens until it is used.

    Groq's library retries rate-limit (429) and server errors on its own,
    waiting between tries, up to `max_retries`.
    """
    if not api_key.strip():
        raise MissingApiKeyError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return ChatGroq(
        model=model,
        api_key=SecretStr(api_key.strip()),  # SecretStr hides the key if the object is printed
        temperature=0,  # no randomness: the same evidence should give the same answer
        max_tokens=max_tokens,
        timeout=timeout_seconds,
        max_retries=max_retries,
        reasoning_effort=reasoning_effort,
    )
