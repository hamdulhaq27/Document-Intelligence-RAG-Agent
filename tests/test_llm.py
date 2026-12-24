"""Tests for app/llm.py. No network is used: building the client sends nothing."""

import pytest

from app.llm import MissingApiKeyError, make_llm

SETTINGS = {
    "model": "openai/gpt-oss-120b",
    "reasoning_effort": "low",
    "timeout_seconds": 30.0,
    "max_retries": 2,
    "max_tokens": 500,
}


@pytest.mark.parametrize("key", ["", "   "])
def test_a_missing_key_gives_a_clear_error(key):
    with pytest.raises(MissingApiKeyError, match=r"\.env"):
        make_llm(api_key=key, **SETTINGS)


def test_settings_reach_the_client():
    llm = make_llm(api_key="gsk_test", **SETTINGS)

    assert llm.model_name == "openai/gpt-oss-120b"
    assert llm.reasoning_effort == "low"
    assert llm.request_timeout == 30.0
    assert llm.max_retries == 2
    assert llm.max_tokens == 500
    assert llm.temperature < 0.001  # ChatGroq turns 0 into a tiny number; Groq rejects 0


def test_the_key_is_not_shown_when_the_client_is_printed():
    llm = make_llm(api_key="gsk_secret_value", **SETTINGS)

    assert "gsk_secret_value" not in repr(llm)
    assert "gsk_secret_value" not in str(llm)


def test_settings_are_sent_with_each_request():
    llm = make_llm(api_key="gsk_test", **SETTINGS)

    params = llm._default_params  # the values ChatGroq adds to every request
    assert params["reasoning_effort"] == "low"
    assert params["max_tokens"] == 500
