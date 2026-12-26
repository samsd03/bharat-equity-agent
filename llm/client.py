import os
import re
import time
from dotenv import load_dotenv
from openai import OpenAI
from llm.config import PROVIDERS, FALLBACK_ORDER

load_dotenv()

MAX_PROMPT_LENGTH = 2000


def validate_prompt(prompt: str) -> str:
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be text")
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise ValueError(f"Prompt cannot exceed {MAX_PROMPT_LENGTH} characters")
    return prompt


def get_provider_api_key(cfg: dict) -> str:
    key_env = cfg["key_env"]
    api_key = os.getenv(key_env)
    if not api_key:
        raise RuntimeError(f"Missing required environment variable: {key_env}")
    return api_key


def retry_delay(error: Exception, attempt: int) -> float:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {})
    for header in ("retry-after", "x-ratelimit-reset-tokens"):
        value = headers.get(header)
        if value:
            match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*s?\s*$", value, re.IGNORECASE)
            if match:
                return min(float(match.group(1)), 60.0)
    message_match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*s", str(error), re.IGNORECASE)
    if message_match:
        return min(float(message_match.group(1)), 60.0)
    return min(2**attempt, 60.0)


def call_llm(messages, tier="fast", max_retries=1, timeout=30):
    if tier not in ("fast", "strong"):
        raise ValueError("tier must be 'fast' or 'strong'")
    last_error = None
    for name in FALLBACK_ORDER:
        cfg = PROVIDERS[name]
        model = cfg["models"][tier]
        try:
            api_key = get_provider_api_key(cfg)
            client = OpenAI(
                base_url=cfg["base_url"],
                api_key=api_key,
                timeout=timeout,
                max_retries=0,  # we handle retries ourselves
            )
        except RuntimeError as exc:
            last_error = str(exc)
            print("FAILED:", last_error)
            continue
        for attempt in range(max_retries + 1):
            try:
                resp = client.chat.completions.create(model=model, messages=messages)
                return resp.choices[0].message.content
            except Exception as e:
                last_error = f"{name}/{model}: {e}"
                print("FAILED:", last_error)
                if attempt < max_retries:
                    time.sleep(retry_delay(e, attempt))
    raise RuntimeError(f"All providers failed: {last_error}")