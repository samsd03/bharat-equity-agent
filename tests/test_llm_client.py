import pytest

from llm.client import get_provider_api_key, retry_delay, validate_prompt


def test_get_provider_api_key_reads_environment(monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "test-secret")

    assert get_provider_api_key({"key_env": "TEST_API_KEY"}) == "test-secret"


def test_get_provider_api_key_reports_missing_environment(monkeypatch):
    monkeypatch.delenv("TEST_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Missing required environment variable: TEST_API_KEY"):
        get_provider_api_key({"key_env": "TEST_API_KEY"})


def test_validate_prompt_strips_whitespace():
    assert validate_prompt("  hello  ") == "hello"


@pytest.mark.parametrize("prompt", ["", "   "])
def test_validate_prompt_rejects_empty(prompt):
    with pytest.raises(ValueError, match="cannot be empty"):
        validate_prompt(prompt)


def test_validate_prompt_enforces_length_limit():
    with pytest.raises(ValueError, match="cannot exceed"):
        validate_prompt("x" * 2001)


def test_retry_delay_uses_provider_retry_after_header():
    class Response:
        headers = {"retry-after": "4.5"}

    class RateLimitError(Exception):
        response = Response()

    assert retry_delay(RateLimitError(), 0) == 4.5


def test_retry_delay_parses_rate_limit_reset_header():
    class Response:
        headers = {"x-ratelimit-reset-tokens": "3.25s"}

    class RateLimitError(Exception):
        response = Response()

    assert retry_delay(RateLimitError(), 0) == 3.25


def test_retry_delay_caps_provider_wait():
    class Response:
        headers = {"retry-after": "90"}

    class RateLimitError(Exception):
        response = Response()

    assert retry_delay(RateLimitError(), 0) == 60.0
